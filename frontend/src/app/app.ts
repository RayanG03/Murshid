import { Component, ElementRef, computed, effect, inject, signal, viewChild } from '@angular/core';
import { NgOptimizedImage } from '@angular/common';
import { ApiService } from './api.service';
import { ChatMessageComponent } from './chat-message/chat-message';
import { plainText } from './format';
import {
  ChatMessage,
  Conversation,
  CorpusInfo,
  FOLLOWUPS,
  HistoryTurn,
  SUGGESTIONS,
  UNIVERSITIES,
  University,
  UniId,
} from './models';
import { SpeechService } from './speech.service';

const STORAGE_KEY = 'murshid_history';
const MAX_CONVERSATIONS = 3;
const MAX_AGE_MS = 3 * 24 * 60 * 60 * 1000;
const HISTORY_TURNS = 3;
const FS_MIN = 0.85;
const FS_MAX = 1.4;
const FS_STEP = 0.15;
const CONNECTION_ERROR = 'تعذّر الاتصال بالخادم، تحقّق من تشغيله ثم أعد المحاولة.';

type BotResult = Omit<ChatMessage, 'id' | 'role' | 'time'>;

const store = {
  get(key: string): string | null {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  },
  set(key: string, value: string): void {
    try {
      localStorage.setItem(key, value);
    } catch {
      // تجاهل
    }
  },
};

@Component({
  selector: 'app-root',
  imports: [ChatMessageComponent, NgOptimizedImage],
  templateUrl: './app.html',
})
export class App {
  private readonly api = inject(ApiService);
  readonly speech = inject(SpeechService);

  readonly universities = UNIVERSITIES;
  readonly followups = FOLLOWUPS;
  readonly maxConversations = MAX_CONVERSATIONS;
  readonly fsMin = FS_MIN;
  readonly fsMax = FS_MAX;

  readonly selected = signal<University>(UNIVERSITIES[0]);
  readonly messages = signal<ChatMessage[]>([]);
  readonly draft = signal('');
  readonly loading = signal(false);
  readonly phase = signal('');

  readonly history = signal<Conversation[]>([]);
  readonly currentId = signal<string | null>(null);

  readonly dark = signal(false);
  readonly autoRead = signal(false);
  readonly fontScale = signal(1);
  readonly copiedId = signal<number | null>(null);

  readonly online = signal<boolean | null>(null);
  readonly model = signal('');
  readonly corpus = signal<Record<string, CorpusInfo>>({});
  /** يتغير كل دقيقة لتحديث «قبل كذا دقيقة» */
  private readonly now = signal(Date.now());

  readonly suggestions = computed(() => SUGGESTIONS[this.selected().id]);

  readonly statusText = computed(() => {
    if (this.online() === false) return 'تعذّر الاتصال بالخادم';
    const c = this.corpus()[this.selected().api];
    if (c) return `متصل · ${c.docs.length} وثائق · ${c.chunks} مقطع`;
    return 'جارِ الاتصال…';
  });

  readonly showFollowups = computed(() => {
    const last = this.messages().at(-1);
    return (
      !this.loading() && !!last && last.role === 'bot' && !last.isError && !last.info && !last.greeting
    );
  });

  readonly hint = computed(() =>
    this.speech.listening()
      ? 'يتم الاستماع، تكلّم الآن...'
      : 'اضغط Enter للإرسال · الإجابات مولّدة آلياً من نصوص اللوائح — راجع المصدر قبل الاعتماد عليها',
  );

  private readonly scrollBox = viewChild<ElementRef<HTMLDivElement>>('scrollBox');
  private readonly input = viewChild<ElementRef<HTMLInputElement>>('questionInput');
  private reqId = 0;

  constructor() {
    this.loadPrefs();
    this.loadHistory();

    // ننزل لآخر المحادثة فقط عند وصول رسالة جديدة أو بدء التحميل، لا عند النسخ أو التقييم
    effect(() => {
      this.currentId();
      this.messages().length;
      this.loading();
      setTimeout(() => {
        const el = this.scrollBox()?.nativeElement;
        if (el) el.scrollTop = el.scrollHeight;
      });
    });

    setInterval(() => this.now.set(Date.now()), 60000);

    this.api
      .health()
      .then((d) => {
        this.model.set(d.model);
        this.online.set(true);
      })
      .catch(() => this.online.set(false));
    this.api
      .corpus()
      .then((d) => this.corpus.set(d))
      .catch(() => {});
  }

  // ===== الجامعة =====
  selectUniversity(u: University): void {
    if (u.id === this.selected().id) return;
    this.setUniversity(u);
  }

  private setUniversity(u: University, reset = true): void {
    this.selected.set(u);
    store.set('uni', u.id);
    if (reset) {
      this.cancelPending();
      this.messages.set([]);
      this.currentId.set(null);
      this.draft.set('');
    }
  }

  // ===== الإرسال =====
  onInput(event: Event): void {
    this.draft.set((event.target as HTMLInputElement).value);
  }

  onKeydown(event: KeyboardEvent): void {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      this.send();
    }
  }

  async send(text?: string): Promise<void> {
    const question = (text ?? this.draft()).trim();
    if (!question || this.loading()) return;
    this.speech.stop();
    const history = this.historyBefore(this.messages(), this.messages().length);
    this.messages.update((list) => [
      ...list,
      { id: this.uid(), role: 'user', text: question, time: this.time() },
    ]);
    this.draft.set('');
    this.syncConversation();
    await this.runAsk(question, history, (msg) => this.messages.update((list) => [...list, msg]));
  }

  retryLast(): void {
    if (this.loading()) return;
    const list = [...this.messages()];
    if (list.at(-1)?.role === 'bot') list.pop();
    this.messages.set(list);
    const qi = this.lastUserIndex(list, list.length);
    if (qi < 0) return;
    this.runAsk(list[qi].text, this.historyBefore(list, qi), (msg) =>
      this.messages.update((l) => [...l, msg]),
    );
  }

  regenerate(m: ChatMessage): void {
    if (this.loading()) return;
    const list = this.messages();
    const idx = list.findIndex((x) => x.id === m.id);
    const qi = this.lastUserIndex(list, idx);
    if (idx < 0 || qi < 0) return;
    this.speech.stop();
    this.runAsk(
      list[qi].text,
      this.historyBefore(list, qi),
      (msg) => this.messages.update((l) => l.map((x) => (x.id === m.id ? { ...msg, id: m.id } : x))),
      true,
    );
  }

  /** يشغّل السؤال ويضع الرد بالدالة place؛ عند الخطأ رسالة خطأ مع زر إعادة المحاولة */
  private async runAsk(
    question: string,
    history: HistoryTurn[],
    place: (msg: ChatMessage) => void,
    keepOnError = false,
  ): Promise<void> {
    const id = ++this.reqId;
    this.loading.set(true);
    let msg: ChatMessage | null = null;
    try {
      const result = await this.ask(question, history, id);
      if (result) msg = this.botMessage(result);
    } catch {
      if (id === this.reqId && !keepOnError) msg = this.botMessage({ text: CONNECTION_ERROR, isError: true });
    }
    if (id !== this.reqId) return;
    this.loading.set(false);
    this.phase.set('');
    if (msg) {
      place(msg);
      if (this.autoRead() && this.speech.ttsSupported && !msg.isError) {
        this.speech.speak(msg.id, plainText(msg.text));
      }
    }
    this.syncConversation();
  }

  /** كل سؤال يمر بمرحلتين: /api/search (المصادر) ثم /api/answer (الإجابة) */
  private async ask(question: string, history: HistoryTurn[], id: number): Promise<BotResult | null> {
    const uni = this.selected().api;
    this.phase.set('يبحث في اللوائح…');
    const s = await this.api.search(question, uni, history);
    if (id !== this.reqId) return null;
    if (s.error) return { text: String(s.error), info: true };
    if (!s.sources?.length) return { text: 'ما لقيت مقاطع مطابقة في لوائح الجامعة.', info: true };

    this.phase.set('يكتب الإجابة…');
    const d = await this.api.answer(question, uni, history);
    if (id !== this.reqId) return null;
    if (d.error) return { text: d.answer || CONNECTION_ERROR, isError: true };

    const notes: string[] = [];
    if (s.rerank_failed) notes.push('تعذّر الترتيب الدقيق للمصادر، فهي مرتبة بدرجة البحث.');
    if (d.model_used && this.model() && d.model_used !== this.model()) {
      notes.push(`أجاب نموذج احتياطي (${d.model_used}) لأن رصيد النموذج الأساسي لا يكفي.`);
    }
    return {
      text: d.answer ?? '',
      sources: d.sources?.length ? d.sources : s.sources,
      cited: d.cited ?? [],
      grounded: !!d.grounded,
      refused: !!d.refused,
      greeting: !!d.greeting,
      notes,
      feedback: null,
    };
  }

  /** آخر الأدوار المكتملة قبل الموضع المعطى، بالشكل الذي يقبله app.py */
  private historyBefore(list: ChatMessage[], index: number): HistoryTurn[] {
    const turns: HistoryTurn[] = [];
    for (let i = 0; i < index; i++) {
      const m = list[i];
      if (m.role !== 'bot' || m.isError || m.greeting || m.info) continue;
      const q = list.slice(0, i).reverse().find((x) => x.role === 'user');
      if (q) turns.push({ question: q.text, answer: m.text });
    }
    return turns.slice(-HISTORY_TURNS);
  }

  private lastUserIndex(list: ChatMessage[], before: number): number {
    for (let i = before - 1; i >= 0; i--) if (list[i].role === 'user') return i;
    return -1;
  }

  /** إلغاء أي طلب جارٍ حتى لا يصل رده لمحادثة أخرى */
  private cancelPending(): void {
    this.speech.stop();
    this.reqId++;
    this.loading.set(false);
    this.phase.set('');
  }

  // ===== أزرار الإجابة =====
  copy(m: ChatMessage): void {
    const text = plainText(m.text);
    const done = () => {
      this.copiedId.set(m.id);
      setTimeout(() => {
        if (this.copiedId() === m.id) this.copiedId.set(null);
      }, 1500);
    };
    const fallback = () => {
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
    };
    if (navigator.clipboard) navigator.clipboard.writeText(text).then(done).catch(fallback);
    else fallback();
  }

  speak(m: ChatMessage): void {
    this.speech.speak(m.id, plainText(m.text));
  }

  rate(m: ChatMessage, value: 'up' | 'down'): void {
    const next = m.feedback === value ? null : value;
    const list = this.messages();
    this.messages.set(list.map((x) => (x.id === m.id ? { ...x, feedback: next } : x)));
    this.syncConversation();
    const qi = this.lastUserIndex(list, list.findIndex((x) => x.id === m.id));
    this.api.feedback(this.selected().api, qi >= 0 ? list[qi].text : '', m.text, next);
  }

  toggleMic(): void {
    this.speech.toggleMic((text) => this.draft.set(text));
  }

  // ===== المحادثات المحفوظة =====
  openConversation(c: Conversation): void {
    this.cancelPending();
    const uni = UNIVERSITIES.find((u) => u.id === c.uni);
    if (uni) this.setUniversity(uni, false);
    this.messages.set([...c.messages]);
    this.currentId.set(c.id);
    this.draft.set('');
  }

  deleteConversation(id: string, ev: Event): void {
    ev.preventDefault();
    ev.stopPropagation();
    this.history.update((list) => list.filter((c) => c.id !== id));
    this.saveHistory();
    if (this.currentId() === id) {
      this.cancelPending();
      this.messages.set([]);
      this.currentId.set(null);
    }
  }

  clearChat(): void {
    this.cancelPending();
    this.messages.set([]);
    this.currentId.set(null);
    this.draft.set('');
    this.input()?.nativeElement.focus();
  }

  private syncConversation(): void {
    const msgs = this.messages();
    if (!msgs.length) return;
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
    this.saveHistory();
  }

  private makeTitle(msgs: ChatMessage[]): string {
    const firstUser = msgs.find((m) => m.role === 'user');
    const t = (firstUser?.text ?? 'محادثة جديدة').trim();
    return t.length > 34 ? t.slice(0, 34) + '…' : t;
  }

  private loadHistory(): void {
    try {
      const parsed: Conversation[] = JSON.parse(store.get(STORAGE_KEY) || '[]');
      const now = Date.now();
      this.history.set(parsed.filter((c) => now - c.updatedAt < MAX_AGE_MS).slice(0, MAX_CONVERSATIONS));
    } catch {
      this.history.set([]);
    }
  }

  private saveHistory(): void {
    store.set(STORAGE_KEY, JSON.stringify(this.history()));
  }

  // ===== التفضيلات =====
  toggleDark(): void {
    this.dark.update((v) => !v);
    this.savePrefs();
  }

  toggleAutoRead(): void {
    this.autoRead.update((v) => !v);
    if (!this.autoRead()) this.speech.stop();
    this.savePrefs();
  }

  biggerFont(): void {
    this.fontScale.update((v) => Math.min(FS_MAX, +(v + FS_STEP).toFixed(2)));
    this.savePrefs();
  }

  smallerFont(): void {
    this.fontScale.update((v) => Math.max(FS_MIN, +(v - FS_STEP).toFixed(2)));
    this.savePrefs();
  }

  private loadPrefs(): void {
    this.dark.set(store.get('murshid_dark') === '1');
    this.autoRead.set(store.get('murshid_autoread') === '1');
    const fs = parseFloat(store.get('murshid_fs') || '1');
    if (!isNaN(fs)) this.fontScale.set(Math.min(FS_MAX, Math.max(FS_MIN, fs)));
    const saved = store.get('uni')?.toLowerCase();
    const uni = UNIVERSITIES.find((u) => u.id === saved);
    if (uni) this.selected.set(uni);
  }

  private savePrefs(): void {
    store.set('murshid_dark', this.dark() ? '1' : '0');
    store.set('murshid_autoread', this.autoRead() ? '1' : '0');
    store.set('murshid_fs', String(this.fontScale()));
  }

  // ===== أدوات صغيرة =====
  uniShort(id: UniId): string {
    return UNIVERSITIES.find((u) => u.id === id)?.short ?? '';
  }

  relativeTime(ts: number): string {
    const min = Math.floor((this.now() - ts) / 60000);
    if (min < 1) return 'الآن';
    if (min < 60) return 'قبل ' + min + ' د';
    const hr = Math.floor(min / 60);
    if (hr < 24) return 'قبل ' + hr + ' س';
    return 'قبل ' + Math.floor(hr / 24) + ' ي';
  }

  private botMessage(result: BotResult): ChatMessage {
    return { feedback: null, ...result, id: this.uid(), role: 'bot', time: this.time() };
  }

  private uid(): number {
    return Date.now() + Math.floor(Math.random() * 100000);
  }

  private time(): string {
    return new Date().toLocaleTimeString('ar-SA', { hour: '2-digit', minute: '2-digit' });
  }
}
