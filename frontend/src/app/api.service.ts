import { Service } from '@angular/core';
import { AnswerReply, CorpusInfo, HistoryTurn, SearchReply } from './models';

/**
 * الاتصال بخادم app.py. العناوين نسبية (/api/...)، فتعمل كما هي حين يخدم app.py
 * الواجهة، ومع ng serve عبر proxy.conf.json.
 */
@Service()
export class ApiService {
  private async post<T>(url: string, body: unknown): Promise<T> {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    let data: T | null = null;
    try {
      data = (await res.json()) as T;
    } catch {
      // رد غير JSON
    }
    if (!data) throw new Error('bad response');
    return data;
  }

  search(question: string, university: string, history: HistoryTurn[]): Promise<SearchReply> {
    return this.post('/api/search', { question, university, history });
  }

  answer(question: string, university: string, history: HistoryTurn[]): Promise<AnswerReply> {
    return this.post('/api/answer', { question, university, history });
  }

  feedback(university: string, question: string, answer: string, feedback: 'up' | 'down' | null): void {
    this.post('/api/feedback', { university, question, answer, feedback }).catch(() => {});
  }

  async health(): Promise<{ chunks: number; model: string }> {
    const res = await fetch('/api/health');
    return res.json();
  }

  async corpus(): Promise<Record<string, CorpusInfo>> {
    const res = await fetch('/api/corpus');
    return res.json();
  }
}
