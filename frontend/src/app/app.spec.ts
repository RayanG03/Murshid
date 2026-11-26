import { TestBed } from '@angular/core/testing';
import { App } from './app';
import { formatAnswer, plainText } from './format';

describe('App', () => {
  beforeEach(async () => {
    // الواجهة تطلب /api/health و /api/corpus عند البدء؛ لا خادم في الاختبار
    globalThis.fetch = (() => Promise.reject(new Error('offline'))) as typeof fetch;
    await TestBed.configureTestingModule({ imports: [App] }).compileComponents();
  });

  it('should create the app', () => {
    const fixture = TestBed.createComponent(App);
    expect(fixture.componentInstance).toBeTruthy();
  });

  it('should default to King Saud University', () => {
    const app = TestBed.createComponent(App).componentInstance;
    expect(app.selected().id).toBe('ksu');
  });

  it('should switch university and clear messages', () => {
    const app = TestBed.createComponent(App).componentInstance;
    app.selectUniversity(app.universities[1]);
    expect(app.selected().id).toBe('kau');
    expect(app.messages().length).toBe(0);
  });
});

describe('formatAnswer', () => {
  it('escapes HTML and marks citations within range', () => {
    const html = formatAnswer('<b>x</b> **مهم** [1] [5]', 2);
    expect(html).toContain('&lt;b&gt;');
    expect(html).toContain('<strong>مهم</strong>');
    expect(html).toContain('<span class="cite" title="المصدر 1">1</span>');
    expect(html).toContain('[5]');
  });

  it('turns markdown tables into HTML tables', () => {
    const html = formatAnswer('| أ | ب |\n|---|---|\n| 1 | 2 |', 0);
    expect(html).toContain('<th>أ</th>');
    expect(html).toContain('<td>2</td>');
  });

  it('strips formatting for copy and speech', () => {
    expect(plainText('**نص** [1]')).toBe('نص');
  });
});
