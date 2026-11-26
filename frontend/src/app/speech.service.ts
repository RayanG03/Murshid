import { Service, signal } from '@angular/core';

interface RecognitionResult {
  0: { transcript: string };
}
interface RecognitionEvent {
  results: ArrayLike<RecognitionResult>;
}
interface Recognition {
  lang: string;
  interimResults: boolean;
  continuous: boolean;
  onresult: ((e: RecognitionEvent) => void) | null;
  onend: (() => void) | null;
  onerror: (() => void) | null;
  start(): void;
  stop(): void;
}
type RecognitionCtor = new () => Recognition;

/** قراءة الإجابات بصوت عربي، والسؤال بالصوت — كلاهما من المتصفح نفسه */
@Service()
export class SpeechService {
  readonly ttsSupported = typeof window !== 'undefined' && 'speechSynthesis' in window;
  private readonly Rec: RecognitionCtor | undefined =
    typeof window === 'undefined'
      ? undefined
      : ((window as unknown as Record<string, RecognitionCtor | undefined>)['SpeechRecognition'] ??
        (window as unknown as Record<string, RecognitionCtor | undefined>)['webkitSpeechRecognition']);
  readonly micSupported = !!this.Rec;

  readonly speakingId = signal<number | null>(null);
  readonly listening = signal(false);
  private recognition: Recognition | null = null;

  speak(id: number, text: string): void {
    if (!this.ttsSupported) return;
    if (this.speakingId() === id) return this.stop();
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = 'ar-SA';
    const arVoice = window.speechSynthesis
      .getVoices()
      .find((v) => (v.lang || '').toLowerCase().startsWith('ar'));
    if (arVoice) u.voice = arVoice;
    const end = () => {
      if (this.speakingId() === id) this.speakingId.set(null);
    };
    u.onend = end;
    u.onerror = end;
    this.speakingId.set(id);
    window.speechSynthesis.speak(u);
  }

  stop(): void {
    if (this.ttsSupported) window.speechSynthesis.cancel();
    this.speakingId.set(null);
  }

  /** يبدأ الاستماع أو يوقفه؛ onText يستلم النص أولاً بأول */
  toggleMic(onText: (text: string) => void): void {
    if (this.listening()) {
      try {
        this.recognition?.stop();
      } catch {
        // تجاهل
      }
      this.listening.set(false);
      return;
    }
    if (!this.Rec) return;
    const rec = new this.Rec();
    rec.lang = 'ar-SA';
    rec.interimResults = true;
    rec.continuous = false;
    rec.onresult = (e) => {
      let txt = '';
      for (let i = 0; i < e.results.length; i++) txt += e.results[i][0].transcript;
      onText(txt);
    };
    rec.onend = rec.onerror = () => this.listening.set(false);
    this.recognition = rec;
    this.listening.set(true);
    rec.start();
  }
}
