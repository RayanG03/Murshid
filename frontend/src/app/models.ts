// أنواع البيانات المشتركة بين الواجهة وخادم app.py

export type UniId = 'ksu' | 'kau';

export interface University {
  id: UniId;
  /** الرمز الذي يقبله app.py في الحقل university */
  api: 'KSU' | 'KAU';
  name: string;
  short: string;
  en: string;
  logo: string;
}

/** بطاقة مصدر كما ترجعها /api/search و /api/answer */
export interface Source {
  n: number;
  chunk_id: string;
  doc_title: string;
  label?: string | null;
  body: string;
  source_url?: string | null;
}

export interface ChatMessage {
  id: number;
  role: 'user' | 'bot';
  text: string;
  time: string;
  feedback?: 'up' | 'down' | null;
  isError?: boolean;
  /** رسالة معلومة من النظام (سؤال ناقص، لا مقاطع…) وليست إجابة */
  info?: boolean;
  greeting?: boolean;
  refused?: boolean;
  grounded?: boolean;
  sources?: Source[];
  cited?: number[];
  notes?: string[];
}

export interface Conversation {
  id: string;
  uni: UniId;
  title: string;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}

export interface HistoryTurn {
  question: string;
  answer: string;
}

export interface SearchReply {
  sources?: Source[];
  error?: string;
  rerank_failed?: boolean;
}

export interface AnswerReply {
  answer?: string;
  error?: boolean | string;
  sources?: Source[];
  cited?: number[];
  grounded?: boolean;
  refused?: boolean;
  greeting?: boolean;
  model_used?: string;
}

export interface CorpusInfo {
  docs: unknown[];
  chunks: number;
}

export const UNIVERSITIES: University[] = [
  {
    id: 'ksu',
    api: 'KSU',
    name: 'جامعة الملك سعود',
    short: 'الملك سعود',
    en: 'King Saud University',
    logo: 'ksu_emblem.png',
  },
  {
    id: 'kau',
    api: 'KAU',
    name: 'جامعة الملك عبدالعزيز',
    short: 'الملك عبدالعزيز',
    en: 'King Abdulaziz University',
    logo: 'kau_logo.png',
  },
];

export const SUGGESTIONS: Record<UniId, string[]> = {
  ksu: [
    'كم مقرر يحق لي الاعتذار عنه في الفصل؟',
    'غبت أكثر من 25% من المحاضرات، وش يصير؟',
    'ما شروط مرتبة الشرف الأولى؟',
    'متى تبدأ اختبارات نهاية الفصل الأول؟',
  ],
  kau: [
    'كم إنذار أكاديمي قبل الفصل؟',
    'متى تنقطع مكافأتي الشهرية؟',
    'ما عقوبة الغش في الاختبار؟',
    'متى يبدأ الفصل الدراسي الأول؟',
  ],
};

/** أسئلة متابعة تظهر بعد كل رد؛ تُرسل مع سجل المحادثة فيفهمها النظام */
export const FOLLOWUPS = ['اشرح لي أكثر', 'لخّص الإجابة بنقاط', 'هل هناك مواعيد محددة؟', 'أعطني مثالاً'];
