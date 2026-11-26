// تنسيق نص الإجابة: خط عريض، أرقام الاستشهاد [1]، جداول Markdown.
// النص يُهرَّب أولاً، فلا يمر أي HTML من النموذج إلى الصفحة.

export function esc(s: unknown): string {
  return String(s ?? '').replace(
    /[&<>"]/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c] ?? c,
  );
}

/** النص المقروء أو المنسوخ: بلا ** ولا أرقام الاستشهاد ولا خطوط الجداول */
export function plainText(text: string): string {
  return String(text || '')
    .replace(/\*\*(.+?)\*\*/g, '$1')
    .replace(/\s*\[\d+\]/g, '')
    .replace(/^\s*\|?[\s\-:|]+\|?\s*$/gm, '')
    .replace(/\|/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function inline(s: string, n: number): string {
  return esc(s)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\[(\d+)\]/g, (m, i: string) =>
      +i >= 1 && +i <= n ? `<span class="cite" title="المصدر ${i}">${i}</span>` : m,
    );
}

const SEPARATOR = /^\s*\|?[\s\-:|]+\|?\s*$/;

export function formatAnswer(text: string, sourceCount: number): string {
  const out: string[] = [];
  const lines = String(text || '').trim().split('\n');
  const cells = (l: string) =>
    l
      .trim()
      .replace(/^\||\|$/g, '')
      .split('|')
      .map((c) => c.trim());

  for (let i = 0; i < lines.length; i++) {
    if (!lines[i].trim().startsWith('|')) {
      out.push(inline(lines[i], sourceCount));
      continue;
    }
    const rows: string[] = [];
    while (i < lines.length && lines[i].trim().startsWith('|')) rows.push(lines[i++]);
    i--;
    const [head, ...rest] = rows.filter((r) => !SEPARATOR.test(r)).map(cells);
    if (!head) continue;
    const th = head.map((c) => `<th>${inline(c, sourceCount)}</th>`).join('');
    const body = rest
      .map((r) => `<tr>${r.map((c) => `<td>${inline(c, sourceCount)}</td>`).join('')}</tr>`)
      .join('');
    out.push(`<div class="tbl"><table><thead><tr>${th}</tr></thead><tbody>${body}</tbody></table></div>`);
  }
  return out
    .join('\n')
    .replace(/\n?(<div class="tbl">)/g, '$1')
    .replace(/(<\/div>)\n/g, '$1');
}
