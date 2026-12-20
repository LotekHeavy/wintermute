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

function unescapeHtml(str) {
  return String(str)
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

export function resolveMapEmbed(rawUrl) {
  let url;
  try {
    url = new URL(String(rawUrl));
  } catch {
    return null;
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") {
    return null;
  }
  const host = url.hostname.toLowerCase();

  if (host === "map.geo.admin.ch") {
    let embedUrl = null;
    if (/^#\/map(?:\?|$)/.test(url.hash)) {
      embedUrl = `https://map.geo.admin.ch/${url.hash.replace(/^#\/map/, "#/embed")}`;
    } else if (/^#\/embed(?:\?|$)/.test(url.hash)) {
      embedUrl = `https://map.geo.admin.ch/${url.hash}`;
    } else if (url.search) {
      embedUrl = `https://map.geo.admin.ch/#/embed${url.search}`;
    }
    if (!embedUrl) return null;
    return {
      provider: "map.geo.admin.ch",
      embedUrl,
      originalUrl: rawUrl,
    };
  }

  if (host === "openstreetmap.org" || host === "www.openstreetmap.org") {
    if (url.pathname === "/export/embed.html" && url.searchParams.get("bbox")) {
      return {
        provider: "openstreetmap.org",
        embedUrl: `https://www.openstreetmap.org/export/embed.html${url.search}`,
        originalUrl: rawUrl,
      };
    }

    let lat = NaN;
    let lon = NaN;
    let z = 14;

    const hashMatch = url.hash.match(
      /map=(\d+(?:\.\d+)?)\/(-?\d+(?:\.\d+)?)\/(-?\d+(?:\.\d+)?)/
    );
    if (hashMatch) {
      z = Number(hashMatch[1]);
      lat = Number(hashMatch[2]);
      lon = Number(hashMatch[3]);
    } else if (url.searchParams.get("zoom")) {
      const qz = Number(url.searchParams.get("zoom"));
      if (Number.isFinite(qz)) z = qz;
    }

    const mlat = url.searchParams.get("mlat");
    const mlon = url.searchParams.get("mlon");
    if (mlat !== null && mlon !== null) {
      const pLat = Number(mlat);
      const pLon = Number(mlon);
      if (Number.isFinite(pLat) && Number.isFinite(pLon)) {
        lat = pLat;
        lon = pLon;
      }
    }

    if (
      !Number.isFinite(lat) ||
      !Number.isFinite(lon) ||
      lat < -90 ||
      lat > 90 ||
      lon < -180 ||
      lon > 180
    ) {
      return null;
    }

    const delta = Math.max(0.002, Math.min(20, 360 / Math.pow(2, z + 2)));
    const minLon = Math.max(-180, lon - delta);
    const maxLon = Math.min(180, lon + delta);
    const minLat = Math.max(-85, lat - delta * 0.65);
    const maxLat = Math.min(85, lat + delta * 0.65);
    const bbox = [minLon, minLat, maxLon, maxLat].map((n) => n.toFixed(5)).join(",");
    const embedUrl = `https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${lat.toFixed(5)},${lon.toFixed(5)}`;

    return {
      provider: "openstreetmap.org",
      embedUrl,
      originalUrl: rawUrl,
    };
  }

  return null;
}

function buildMapCardHtml(embed, label, { deferIframes = false } = {}) {
  const title = (label && label.trim()) || embed.provider;
  const escapedTitle = escapeHtml(title);
  const escapedEmbed = escapeHtml(embed.embedUrl);
  const escapedOriginal = escapeHtml(embed.originalUrl);
  const escapedProvider = escapeHtml(embed.provider);
  const frameHtml = deferIframes
    ? `<div class="media-map-placeholder">Karte wird geladen…</div>`
    : `<iframe class="media-map-frame" src="${escapedEmbed}" title="${escapedTitle}" loading="lazy" referrerpolicy="no-referrer" sandbox="allow-scripts allow-same-origin"></iframe>`;
  return (
    `<figure class="media-card media-map-card">` +
    frameHtml +
    `<figcaption class="media-caption">` +
    `<span class="media-title">${escapedTitle}</span>` +
    `<a class="media-origin-link" href="${escapedOriginal}" target="_blank" rel="noopener noreferrer">Auf ${escapedProvider} öffnen ↗</a>` +
    `</figcaption>` +
    `</figure>`
  );
}

function buildImageCardHtml(rawUrl, alt) {
  let url;
  try {
    url = new URL(String(rawUrl));
  } catch {
    return null;
  }
  if (url.protocol !== "https:") {
    return null;
  }
  const cleanAlt = (alt || "").trim();
  const escapedUrl = escapeHtml(url.toString());
  const escapedAlt = escapeHtml(cleanAlt);
  const escapedTitle = escapeHtml(cleanAlt || url.hostname);
  return (
    `<figure class="media-card media-image-card">` +
    `<a class="media-image-link" href="${escapedUrl}" target="_blank" rel="noopener noreferrer" title="Originalbild in neuem Tab öffnen">` +
    `<img class="media-image" src="${escapedUrl}" alt="${escapedAlt}" loading="lazy" referrerpolicy="no-referrer">` +
    `</a>` +
    `<figcaption class="media-caption">` +
    `<span class="media-title">${escapedTitle}</span>` +
    `<a class="media-origin-link" href="${escapedUrl}" target="_blank" rel="noopener noreferrer">Original öffnen ↗</a>` +
    `</figcaption>` +
    `</figure>`
  );
}

function renderInline(raw, opts = {}) {
  const embedMedia = opts.embedMedia !== false;
  const deferIframes = Boolean(opts.deferIframes);
  const mediaCards = Array.isArray(opts.mediaCards) ? opts.mediaCards : null;
  const seenEmbedUrls = opts.seenEmbedUrls || new Set();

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

  // Markdown images ![alt](https://...) BEFORE links
  text = text.replace(
    /!\[([^\]]*)\]\((https?:\/\/[^\s)]+)\)/g,
    (_m, escapedAlt, escapedUrl) => {
      const rawUrl = unescapeHtml(escapedUrl);
      const rawAlt = unescapeHtml(escapedAlt);
      if (embedMedia && mediaCards) {
        const cardHtml = buildImageCardHtml(rawUrl, rawAlt);
        if (cardHtml) {
          mediaCards.push(cardHtml);
          return "";
        }
      }
      const label = escapedAlt || escapedUrl;
      return stash(
        `<a href="${escapeHtml(rawUrl)}" target="_blank" rel="noopener noreferrer">${label} ↗</a>`
      );
    }
  );

  // Safe links [label](https://...)
  text = text.replace(
    /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
    (_m, label, escapedUrl) => {
      const rawUrl = unescapeHtml(escapedUrl);
      const rawLabel = unescapeHtml(label);
      if (embedMedia && mediaCards) {
        const embed = resolveMapEmbed(rawUrl);
        if (embed && !seenEmbedUrls.has(embed.embedUrl)) {
          seenEmbedUrls.add(embed.embedUrl);
          mediaCards.push(buildMapCardHtml(embed, rawLabel, { deferIframes }));
        }
      }
      return stash(
        `<a href="${escapeHtml(rawUrl)}" target="_blank" rel="noopener noreferrer">${label}</a>`
      );
    }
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

export function renderMarkdown(markdown, options = {}) {
  if (!markdown) return "";
  const embedMedia = options.embedMedia !== false;
  const deferIframes = Boolean(options.deferIframes);
  const seenEmbedUrls = options.seenEmbedUrls || new Set();
  const renderInlineWithMedia = (text, mediaCards) =>
    renderInline(text, { embedMedia, deferIframes, mediaCards, seenEmbedUrls });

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
      out.push(`<h${level}>${renderInline(headingMatch[2], { embedMedia, deferIframes })}</h${level}>`);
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
      out.push(
        `<blockquote>${renderMarkdown(quoteLines.join("\n"), {
          embedMedia,
          deferIframes,
          seenEmbedUrls,
        })}</blockquote>`
      );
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
        .map((h) => `<th>${renderInline(h, { embedMedia, deferIframes })}</th>`)
        .join("")}</tr></thead>`;
      const tbody = `<tbody>${rows
        .map(
          (r) =>
            `<tr>${headers
              .map((_, idx) => `<td>${renderInline(r[idx] || "", { embedMedia, deferIframes })}</td>`)
              .join("")}</tr>`
        )
        .join("")}</tbody>`;
      out.push(`<div class="table-wrap"><table>${thead}${tbody}</table></div>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      const mediaCards = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineWithMedia(lines[i].replace(/^\s*[-*+]\s+/, ""), mediaCards)}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      if (mediaCards.length) out.push(mediaCards.join("\n"));
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      const mediaCards = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInlineWithMedia(lines[i].replace(/^\s*\d+\.\s+/, ""), mediaCards)}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      if (mediaCards.length) out.push(mediaCards.join("\n"));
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
    const mediaCards = [];
    const rendered = renderInlineWithMedia(paraLines.join(" "), mediaCards).trim();
    if (rendered) {
      out.push(`<p>${rendered}</p>`);
    }
    if (mediaCards.length) {
      out.push(mediaCards.join("\n"));
    }
  }

  return out.join("\n");
}
