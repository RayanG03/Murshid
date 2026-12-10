import { Component, signal, computed, effect, inject, ElementRef, viewChild } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { DomSanitizer, SafeHtml } from '@angular/platform-browser';

// مصدر واحد يرجّعه الباك اند مع الإجابة
export interface Source {
  title: string;
  page?: string | number;
  snippet?: string;
  url?: string;
}

interface ChatMessage {
  id: number;
  role: 'user' | 'bot';
  text: string;
  // الإجابة بعد تنسيقها في الخادم (answer_format.py): جداول وخط عريض ونقاط وأزرار المصادر
  html?: string;
  time: string;
  isError?: boolean;
  sources?: Source[];
}

interface University {
  id: 'ksu' | 'kau';
  name: string;
  short: string;
  logo: string;
}

interface AskResult {
  answer: string;
  html?: string;
  sources: Source[];
}

// جزء من نص الإجابة: نص عادي أو رقم مصدر
type Part = { text: string; ref?: undefined } | { ref: number; text?: undefined };

interface Conversation {
  id: string;
  uni: 'ksu' | 'kau';
  title: string;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}

const STORAGE_KEY = 'murshid_history';
const MAX_CONVERSATIONS = 3;
const MAX_AGE_MS = 3 * 24 * 60 * 60 * 1000;

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [FormsModule],
  templateUrl: './app.html',
  styleUrl: './app.css',
})
export class App {
  readonly universities: University[] = [
    { id: 'ksu', name: 'جامعة الملك سعود', short: 'الملك سعود', logo: 'ksu_emblem.png' },
    { id: 'kau', name: 'جامعة الملك عبدالعزيز', short: 'الملك عبدالعزيز', logo: 'kau_logo.png' },
  ];

  // إذا ما لقى صورة الشعار يرجع للرمز النصي
  readonly logoFailed = signal<Record<string, boolean>>({});

  private readonly sanitizer = inject(DomSanitizer);
  // HTML موثوق لكل نص مرة واحدة: كائن جديد في كل دورة يجعل Angular يعيد كتابة الإجابة كل مرة
  private readonly trustedHtml = new Map<string, SafeHtml>();

  // المصدر المفتوح حالياً
  readonly openSrc = signal<{ msgId: number; index: number } | null>(null);

  // الميكروفون
  readonly listening = signal(false);
  readonly micSupported = signal(
    typeof window !== 'undefined' &&
      !!((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition),
  );
  private recognition: any = null;

  readonly selected = signal<University>(this.universities[0]);
  readonly messages = signal<ChatMessage[]>([]);
  readonly draft = signal('');
  readonly loading = signal(false);

  readonly history = signal<Conversation[]>([]);
  readonly currentId = signal<string | null>(null);

  readonly dark = signal(false);
  readonly fontScale = signal(1);
  readonly copiedId = signal<number | null>(null);

  private readonly FS_MIN = 0.85;
  private readonly FS_MAX = 1.4;
  private readonly FS_STEP = 0.15;

  readonly suggestions = computed(() =>
    this.selected().id === 'ksu'
      ? [
          'ما هي شروط القبول في كلية علوم الحاسب؟',
          'متى يبدأ التسجيل للفصل الدراسي الأول؟',
          'كيف أحسب معدلي التراكمي؟',
          'ما هي مواعيد الاختبارات النهائية؟',
        ]
      : [
          'ما هي التخصصات المتاحة في كلية الحاسبات؟',
          'كيف أقدّم على المنح الدراسية؟',
          'ما هي إجراءات تأجيل الفصل الدراسي؟',
          'أين أجد الجدول الدراسي؟',
        ],
  );

  private readonly scrollBox = viewChild<ElementRef<HTMLDivElement>>('scrollBox');
  private readonly questionInput = viewChild<ElementRef<HTMLInputElement>>('questionInput');

  /** يفرّغ الحقل في الإشارة وفي الصفحة معاً (الربط [value] لا يعيد الكتابة إن بقيت القيمة فارغة) */
  private clearDraft(): void {
    this.draft.set('');
    const el = this.questionInput()?.nativeElement;
    if (el) el.value = '';
  }

  constructor() {
    this.loadPrefs();
    this.loadHistory();

    // التمرير التلقائي لآخر رسالة
    effect(() => {
      this.messages();
      this.loading();
      setTimeout(() => {
        const el = this.scrollBox()?.nativeElement;
        if (el) el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
      }, 0);
    });

    // زر المصدر المفتوح يتلوّن داخل الإجابات المنسقة (أزرارها من الخادم لا من القالب)
    effect(() => {
      const cur = this.openSrc();
      this.messages();
      setTimeout(() => {
        document.querySelectorAll<HTMLElement>('.answer-md[data-msg]').forEach((box) => {
          box.querySelectorAll<HTMLElement>('.cite[data-ref]').forEach((btn) => {
            const on = !!cur && cur.msgId === +box.dataset['msg']! && cur.index === +btn.dataset['ref']!;
            btn.classList.toggle('on', on);
          });
        });
      }, 0);
    });

    // حفظ المحادثات في المتصفّح
    effect(() => {
      this.saveHistory(this.history());
    });
  }

  uniById(id: 'ksu' | 'kau'): University {
    return this.universities.find((u) => u.id === id)!;
  }

  markLogoFailed(id: string): void {
    this.logoFailed.update((m) => ({ ...m, [id]: true }));
  }

  // ===== المصادر =====
  // يقسم نص الإجابة إلى نص وأرقام مثل [1] و [2]
  parts(text: string): Part[] {
    const out: Part[] = [];
    const re = /\[(\d+)\]/g;
    let last = 0;
    let m: RegExpExecArray | null;
    while ((m = re.exec(text)) !== null) {
      if (m.index > last) out.push({ text: text.slice(last, m.index) });
      out.push({ ref: +m[1] });
      last = m.index + m[0].length;
    }
    if (last < text.length) out.push({ text: text.slice(last) });
    return out;
  }

  /** HTML الإجابة كما نسّقه الخادم. نصه مأمون هناك: markdown-it يُظهر أي وسم من النموذج نصاً */
  answerHtml(html: string): SafeHtml {
    let safe = this.trustedHtml.get(html);
    if (!safe) {
      safe = this.sanitizer.bypassSecurityTrustHtml(html);
      this.trustedHtml.set(html, safe);
    }
    return safe;
  }

  /** نقرة داخل الإجابة المنسقة: إن كانت على رقم مصدر يُفتح المصدر */
  onAnswerClick(event: MouseEvent, msgId: number): void {
    const btn = (event.target as HTMLElement).closest<HTMLElement>('.cite[data-ref]');
    if (btn) this.toggleSource(msgId, +btn.dataset['ref']!);
  }

  toggleSource(msgId: number, index: number): void {
    const cur = this.openSrc();
    this.openSrc.set(cur && cur.msgId === msgId && cur.index === index ? null : { msgId, index });
  }

  isOpen(msgId: number, index: number): boolean {
    const cur = this.openSrc();
    return !!cur && cur.msgId === msgId && cur.index === index;
  }

  openedSource(m: ChatMessage): Source | null {
    const cur = this.openSrc();
    if (!cur || cur.msgId !== m.id) return null;
    return m.sources?.[cur.index - 1] ?? null;
  }

  // ===== الميكروفون =====
  toggleMic(): void {
    if (this.listening()) {
      this.stopMic();
      return;
    }
    const SR = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SR) {
      this.micSupported.set(false);
      return;
    }
    const rec = new SR();
    rec.lang = 'ar-SA';
    rec.interimResults = true;
    rec.continuous = false;
    rec.onresult = (e: any) => {
      let txt = '';
      for (let i = 0; i < e.results.length; i++) txt += e.results[i][0].transcript;
      this.draft.set(txt);
    };
    rec.onend = () => this.listening.set(false);
    rec.onerror = () => this.listening.set(false);
    this.recognition = rec;
    this.listening.set(true);
    rec.start();
  }

  private stopMic(): void {
    try {
      this.recognition?.stop();
    } catch {
      // تجاهل
    }
    this.listening.set(false);
  }

  selectUniversity(u: University): void {
    if (u.id === this.selected().id) return;
    this.openSrc.set(null);
    this.selected.set(this.universities.find((x) => x.id === u.id)!);
    this.messages.set([]);
    this.clearDraft();
    this.currentId.set(null);
  }

  useSuggestion(text: string): void {
    this.draft.set(text);
    this.send();
  }

  openConversation(c: Conversation): void {
    this.openSrc.set(null);
    const uni = this.universities.find((u) => u.id === c.uni);
    if (uni) this.selected.set(uni);
    this.messages.set([...c.messages]);
    this.currentId.set(c.id);
    this.clearDraft();
  }

  deleteConversation(id: string, ev: Event): void {
    ev.stopPropagation();
    this.history.update((list) => list.filter((c) => c.id !== id));
    if (this.currentId() === id) {
      this.messages.set([]);
      this.currentId.set(null);
    }
  }

  clearChat(): void {
    this.openSrc.set(null);
    this.messages.set([]);
    this.currentId.set(null);
    this.clearDraft();
  }

  async send(): Promise<void> {
    const question = this.draft().trim();
    if (!question || this.loading()) return;

    this.messages.update((m) => [
      ...m,
      { id: this.uid(), role: 'user', text: question, time: this.time() },
    ]);
    this.clearDraft();
    this.loading.set(true);
    this.syncConversation();

    try {
      const res = await this.ask(question);
      this.messages.update((m) => [
        ...m,
        { id: this.uid(), role: 'bot', text: res.answer, html: res.html, time: this.time(), sources: res.sources },
      ]);
    } catch {
      this.messages.update((m) => [...m, this.errorMsg()]);
    } finally {
      this.loading.set(false);
      this.syncConversation();
    }
  }

  // إعادة المحاولة بعد خطأ في الاتصال
  async retryLast(): Promise<void> {
    if (this.loading()) return;
    const list = this.messages();
    let q = '';
    for (let i = list.length - 1; i >= 0; i--) {
      if (list[i].role === 'user') {
        q = list[i].text;
        break;
      }
    }
    if (!q) return;

    this.messages.update((l) =>
      l.length && l[l.length - 1].role === 'bot' ? l.slice(0, -1) : l,
    );
    this.loading.set(true);
    try {
      const res = await this.ask(q);
      this.messages.update((m) => [
        ...m,
        { id: this.uid(), role: 'bot', text: res.answer, html: res.html, time: this.time(), sources: res.sources },
      ]);
    } catch {
      this.messages.update((m) => [...m, this.errorMsg()]);
    } finally {
      this.loading.set(false);
      this.syncConversation();
    }
  }

  // إعادة توليد إجابة معيّنة
  async regenerate(m: ChatMessage): Promise<void> {
    if (this.loading()) return;
    const list = this.messages();
    const idx = list.findIndex((x) => x.id === m.id);
    if (idx < 0) return;

    let q = '';
    for (let i = idx - 1; i >= 0; i--) {
      if (list[i].role === 'user') {
        q = list[i].text;
        break;
      }
    }
    if (!q) return;

    this.loading.set(true);
    try {
      const res = await this.ask(q);
      this.messages.update((l) =>
        l.map((x) =>
          x.id === m.id ? { ...x, text: res.answer, html: res.html, sources: res.sources, time: this.time() } : x,
        ),
      );
    } catch {
      // نُبقي الإجابة القديمة عند الفشل
    } finally {
      this.loading.set(false);
      this.syncConversation();
    }
  }

  // نسخ الإجابة
  copy(m: ChatMessage): void {
    const done = () => {
      this.copiedId.set(m.id);
      setTimeout(() => {
        if (this.copiedId() === m.id) this.copiedId.set(null);
      }, 1500);
    };
    try {
      navigator.clipboard.writeText(m.text).then(done).catch(() => this.fallbackCopy(m.text, done));
    } catch {
      this.fallbackCopy(m.text, done);
    }
  }

  private fallbackCopy(text: string, done: () => void): void {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      done();
    } catch {
      // تجاهل
    }
  }

  toggleDark(): void {
    this.dark.set(!this.dark());
    this.savePref();
  }

  biggerFont(): void {
    this.fontScale.set(Math.min(this.FS_MAX, +(this.fontScale() + this.FS_STEP).toFixed(2)));
    this.savePref();
  }

  smallerFont(): void {
    this.fontScale.set(Math.max(this.FS_MIN, +(this.fontScale() - this.FS_STEP).toFixed(2)));
    this.savePref();
  }

  private loadPrefs(): void {
    if (typeof localStorage === 'undefined') return;
    try {
      this.dark.set(localStorage.getItem('murshid_dark') === '1');
      const fs = parseFloat(localStorage.getItem('murshid_fs') || '1');
      if (!isNaN(fs)) this.fontScale.set(Math.min(this.FS_MAX, Math.max(this.FS_MIN, fs)));
    } catch {
      // تجاهل
    }
  }

  private savePref(): void {
    if (typeof localStorage === 'undefined') return;
    try {
      localStorage.setItem('murshid_dark', this.dark() ? '1' : '0');
      localStorage.setItem('murshid_fs', String(this.fontScale()));
    } catch {
      // تجاهل
    }
  }

  uniShort(id: 'ksu' | 'kau'): string {
    return this.universities.find((u) => u.id === id)?.short ?? '';
  }

  relativeTime(ts: number): string {
    const min = Math.floor((Date.now() - ts) / 60000);
    if (min < 1) return 'الآن';
    if (min < 60) return 'قبل ' + min + ' د';
    const hr = Math.floor(min / 60);
    if (hr < 24) return 'قبل ' + hr + ' س';
    return 'قبل ' + Math.floor(hr / 24) + ' ي';
  }

  private errorMsg(): ChatMessage {
    return {
      id: this.uid(),
      role: 'bot',
      text: 'تعذّر الاتصال بالخادم، تحقّق من تشغيله ثم أعد المحاولة.',
      time: this.time(),
      isError: true,
    };
  }

  private uid(): number {
    return Date.now() + Math.floor(Math.random() * 100000);
  }

  private syncConversation(): void {
    const msgs = this.messages();
    if (msgs.length === 0) return;

    const now = Date.now();
    const title = this.makeTitle(msgs);
    const id = this.currentId();

    if (!id) {
      const newId = 'c_' + now + '_' + Math.random().toString(36).slice(2, 7);
      this.currentId.set(newId);
      const conv: Conversation = {
        id: newId,
        uni: this.selected().id,
        title,
        messages: [...msgs],
        createdAt: now,
        updatedAt: now,
      };
      this.history.update((list) => [conv, ...list].slice(0, MAX_CONVERSATIONS));
    } else {
      this.history.update((list) =>
        list.map((c) => (c.id === id ? { ...c, title, messages: [...msgs], updatedAt: now } : c)),
      );
    }
  }

  private makeTitle(msgs: ChatMessage[]): string {
    const firstUser = msgs.find((m) => m.role === 'user');
    const t = (firstUser?.text ?? 'محادثة جديدة').trim();
    return t.length > 34 ? t.slice(0, 34) + '…' : t;
  }

  private loadHistory(): void {
    if (typeof localStorage === 'undefined') return;
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed: Conversation[] = JSON.parse(raw);
      const now = Date.now();
      const fresh = parsed
        .filter((c) => now - c.updatedAt < MAX_AGE_MS)
        .slice(0, MAX_CONVERSATIONS)
        .map((c) => ({
          ...c,
          messages: c.messages.map((m) => ({
            id: m.id ?? this.uid(),
            role: m.role,
            text: m.text,
            html: typeof m.html === 'string' ? m.html : undefined,
            time: m.time,
            isError: m.isError ?? false,
            sources: m.sources ?? [],
          })),
        }));
      this.history.set(fresh);
    } catch {
      // تجاهل
    }
  }

  private saveHistory(list: Conversation[]): void {
    if (typeof localStorage === 'undefined') return;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
    } catch {
      // تجاهل
    }
  }

  /** رمز الجامعة كما يقبله app.py (KSU / KAU) */
  private apiUni(): string {
    return this.selected().id.toUpperCase();
  }

  // استدعاء الخادم app.py (/api/answer). المهلة طويلة لأن توليد الإجابة قد يأخذ دقيقة.
  // يرجع app.py كل مصدر بالشكل { n, doc_title, label, body, source_url } فنحوّله لشكل الواجهة.
  private async ask(question: string): Promise<AskResult> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 150000);
    try {
      const res = await fetch('/api/answer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, university: this.apiUni() }),
        signal: controller.signal,
      });
      if (!res.ok) throw new Error('bad response');
      const data = await res.json();
      if (data.error && !data.answer) throw new Error(String(data.error));
      const raw: any[] = [...(data.sources ?? [])].sort((a, b) => (a.n ?? 0) - (b.n ?? 0));
      return {
        answer: data.answer ?? 'لم يصل رد من النظام.',
        html: data.answer_html ?? undefined,
        sources: raw.map((s) => ({
          title: [s.doc_title, s.label].filter(Boolean).join(' — '),
          snippet: s.body,
          url: s.source_url ?? undefined,
        })),
      };
    } finally {
      clearTimeout(timer);
    }
  }

  private time(): string {
    return new Date().toLocaleTimeString('ar-SA', { hour: '2-digit', minute: '2-digit' });
  }
}
