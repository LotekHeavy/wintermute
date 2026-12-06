/**
 * Self-contained, HTML-escaping-first Markdown renderer (zero external CDNs).
 */
export function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const _LATEX_SYMBOLS = [
  [/\\longrightarrow\b/g, "→"],
  [/\\rightarrow\b/g, "→"],
  [/\\to\b/g, "→"],
  [/\\longleftarrow\b/g, "←"],
  [/\\leftarrow\b/g, "←"],
  [/\\leftrightarrow\b/g, "↔"],
  [/\\Rightarrow\b/g, "⇒"],
  [/\\Leftarrow\b/g, "⇐"],
  [/\\Leftrightarrow\b/g, "⇔"],
  [/\\approx\b/g, "≈"],
  [/\\neq\b/g, "≠"],
  [/\\leq\b/g, "≤"],
  [/\\le\b/g, "≤"],
  [/\\geq\b/g, "≥"],
  [/\\ge\b/g, "≥"],
  [/\\times\b/g, "×"],
  [/\\cdot\b/g, "·"],
  [/\\pm\b/g, "±"],
  [/\\div\b/g, "÷"],
  [/\\infty\b/g, "∞"],
  [/\\degree\b/g, "°"],
  [/\^\\circ\b/g, "°"],
  [/\\pi\b/g, "π"],
  [/\\mu\b/g, "μ"],
  [/\\Delta\b/g, "Δ"],
  [/\\alpha\b/g, "α"],
  [/\\beta\b/g, "β"],
  [/\\gamma\b/g, "γ"],
  [/\\euro\b/g, "€"],
  [/\\%/g, "%"],
  [/\\,/g, " "],
  [/\\;/g, " "],
  [/\\\s/g, " "],
];

function formatLatex(escapedExpr) {
  let s = escapedExpr.trim();
  s = s.replace(/\\(?:text|mathrm|mathbf|mathit)\{([^{}]+)\}/g, "$1");
  s = s.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, "($1)/($2)");
  for (const [re, sym] of _LATEX_SYMBOLS) {
    s = s.replace(re, sym);
  }
  s = s.replace(/\^\{([^{}]+)\}/g, "<sup>$1</sup>");
  s = s.replace(/_\{([^{}]+)\}/g, "<sub>$1</sub>");
  s = s.replace(/\^([A-Za-z0-9])/g, "<sup>$1</sup>");
  s = s.replace(/_([A-Za-z0-9])/g, "<sub>$1</sub>");
  return s.trim();
}

function renderInline(raw) {
  const tokens = [];
  const stash = (html) => {
    const idx = tokens.length;
    tokens.push(html);
    return `\u0000TOK${idx}\u0000`;
  };

  let text = escapeHtml(raw).replace(/`([^`]+)`/g, (_m, code) =>
    stash(`<code class="inline-code">${code}</code>`)
  );

  // Inline LaTeX \(...\) and $...$ (avoid matching currency like "$100 and $200")
  text = text.replace(/\\\((.+?)\\\)/g, (_m, expr) => {
    const formatted = formatLatex(expr);
    return stash(
      formatted.length <= 3 ? formatted : `<span class="math-inline">${formatted}</span>`
    );
  });
  text = text.replace(/\$(?!\d)(.+?)(?<!\s)\$/g, (_m, expr) => {
    const formatted = formatLatex(expr);
    return stash(
      formatted.length <= 3 ? formatted : `<span class="math-inline">${formatted}</span>`
    );
  });

  // Safe links [label](https://...)
  text = text.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_m, label, url) =>
      `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`
  );

  // Bold, italic, strikethrough
  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/__([^_]+)__/g, "<strong>$1</strong>");
  text = text.replace(/(?<!\*)\*([^*]+)\*(?!\*)/g, "<em>$1</em>");
  text = text.replace(/~~([^~]+)~~/g, "<del>$1</del>");

  return text.replace(/\u0000TOK(\d+)\u0000/g, (_m, i) => tokens[Number(i)]);
}

function isTableSeparator(line) {
  return /^\s*\|?(\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/.test(line);
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

export function renderMarkdown(markdown) {
  if (!markdown) return "";
  const lines = String(markdown).replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code blocks ```lang
    const fenceMatch = line.match(/^```([^\s`]*)\s*$/);
    if (fenceMatch) {
      const lang = fenceMatch[1] || "text";
      const codeLines = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      const escapedCode = escapeHtml(codeLines.join("\n"));
      out.push(
        `<div class="code-block">` +
          `<div class="code-header"><span class="code-lang">${escapeHtml(lang)}</span>` +
          `<button type="button" class="copy-code-btn">Kopieren</button></div>` +
          `<pre><code>${escapedCode}</code></pre>` +
          `</div>`
      );
      continue;
    }

    // Display math block $$...$$
    if (/^\s*\$\$\s*$/.test(line)) {
      const mathLines = [];
      i++;
      while (i < lines.length && !/^\s*\$\$\s*$/.test(lines[i])) {
        mathLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      out.push(`<div class="math-block">${formatLatex(escapeHtml(mathLines.join(" ")))}</div>`);
      continue;
    }
    const singleDisplayMath = line.match(/^\s*\$\$(.+?)\$\$\s*$/);
    if (singleDisplayMath) {
      out.push(`<div class="math-block">${formatLatex(escapeHtml(singleDisplayMath[1]))}</div>`);
      i++;
      continue;
    }

    // Blank line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Headings
    const headingMatch = line.match(/^(#{1,6})\s+(.*)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      out.push(`<h${level}>${renderInline(headingMatch[2])}</h${level}>`);
      i++;
      continue;
    }

    // Horizontal rule
    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      out.push("<hr>");
      i++;
      continue;
    }

    // Blockquote
    if (/^\s*>/.test(line)) {
      const quoteLines = [];
      while (i < lines.length && /^\s*>/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i++;
      }
      out.push(`<blockquote>${renderMarkdown(quoteLines.join("\n"))}</blockquote>`);
      continue;
    }

    // Markdown Table
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparator(lines[i + 1])
    ) {
      const headers = splitTableRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        rows.push(splitTableRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers
        .map((h) => `<th>${renderInline(h)}</th>`)
        .join("")}</tr></thead>`;
      const tbody = `<tbody>${rows
        .map(
          (r) =>
            `<tr>${headers
              .map((_, idx) => `<td>${renderInline(r[idx] || "")}</td>`)
              .join("")}</tr>`
        )
        .join("")}</tbody>`;
      out.push(`<div class="table-wrap"><table>${thead}${tbody}</table></div>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*[-*+]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    // Paragraph
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^```([^\s`]*)\s*$/.test(lines[i]) &&
      !/^\s*\$\$\s*$/.test(lines[i]) &&
      !/^\s*\$\$(.+?)\$\$\s*$/.test(lines[i]) &&
      !/^#{1,6}\s+(.*)$/.test(lines[i]) &&
      !/^\s*>/.test(lines[i]) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    if (paraLines.length === 0) {
      paraLines.push(lines[i]);
      i++;
    }
    out.push(`<p>${renderInline(paraLines.join(" "))}</p>`);
  }

  return out.join("\n");
}
