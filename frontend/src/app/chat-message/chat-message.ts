import { Component, ElementRef, computed, inject, input, output, signal } from '@angular/core';
import { formatAnswer } from '../format';
import { ChatMessage } from '../models';

/** صف رسالة واحدة: الفقاعة، المصادر، وأزرار الإجابة */
@Component({
  selector: 'app-chat-message',
  templateUrl: './chat-message.html',
  host: { class: 'row', '[class.me]': "message().role === 'user'" },
})
export class ChatMessageComponent {
  readonly message = input.required<ChatMessage>();
  readonly loading = input(false);
  readonly copied = input(false);
  readonly speaking = input(false);
  readonly ttsSupported = input(false);

  readonly copyMsg = output<void>();
  readonly speakMsg = output<void>();
  readonly regenerate = output<void>();
  readonly rate = output<'up' | 'down'>();
  readonly retry = output<void>();

  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);

  /** هل قائمة المصادر مفتوحة، وأي المصادر مفتوحة داخلها */
  readonly listOpen = signal(false);
  readonly openSources = signal<ReadonlySet<number>>(new Set());
  readonly flashing = signal<number | null>(null);

  readonly isBot = computed(() => this.message().role === 'bot');
  readonly isAnswer = computed(() => {
    const m = this.message();
    return m.role === 'bot' && !m.isError && !m.info;
  });

  readonly html = computed(() => {
    const m = this.message();
    return formatAnswer(m.text, (m.sources ?? []).length);
  });

  readonly citedSet = computed(() => new Set(this.message().cited ?? []));

  readonly showSources = computed(() => {
    const m = this.message();
    return !!m.sources?.length && !m.greeting;
  });

  readonly sourcesLabel = computed(() => {
    const total = this.message().sources?.length ?? 0;
    const cited = this.citedSet().size;
    return cited ? `المصادر (${total}) · استُشهد بـ ${cited}` : `المصادر (${total})`;
  });

  readonly ungrounded = computed(() => {
    const m = this.message();
    return !m.isError && !m.info && !m.greeting && !m.refused && m.grounded === false;
  });

  onListToggle(event: Event): void {
    this.listOpen.set((event.target as HTMLDetailsElement).open);
  }

  onSourceToggle(n: number, event: Event): void {
    const isOpen = (event.target as HTMLDetailsElement).open;
    this.openSources.update((set) => {
      const next = new Set(set);
      if (isOpen) next.add(n);
      else next.delete(n);
      return next;
    });
  }

  /** الضغط على رقم استشهاد [1] يفتح المصدر نفسه ويبرزه */
  onTextClick(event: MouseEvent): void {
    const cite = (event.target as HTMLElement).closest('.cite');
    if (!cite) return;
    const n = Number(cite.textContent);
    if (!n) return;
    this.listOpen.set(true);
    this.openSources.update((set) => new Set(set).add(n));
    this.flashing.set(n);
    setTimeout(() => {
      this.host.nativeElement
        .querySelector(`#src-${this.message().id}-${n}`)
        ?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
    setTimeout(() => {
      if (this.flashing() === n) this.flashing.set(null);
    }, 1400);
  }
}
