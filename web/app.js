/**
 * BI RAG Agent — Intelligence Workspace client.
 *
 * Dependency-free and build-free so web/ runs on Vercel (served by FastAPI or CDN)
 * and GitHub Pages unchanged. Every API value is inserted via textContent or
 * text nodes (never markup parsing), so document/SQL content cannot inject HTML.
 */
(function () {
  "use strict";

  var CONFIG = window.BI_RAG_CONFIG || {};
  var STORAGE_KEY = "bi-rag.api-base";
  var API_KEY_STORAGE = "bi-rag.api-key";
  var HEALTH_INTERVAL_MS = 60000;
  var REQUEST_TIMEOUT_MS = 120000;
  var SVG_NS = "http://www.w3.org/2000/svg";

  var PRESETS = {
    auto: {
      allowSql: true,
      sourceKind: "",
      alpha: "",
      topK: "",
      desc: "Auto Agent: the LLM decides between search_documents and live SQL tools (or both).",
    },
    docs: {
      allowSql: false,
      sourceKind: "document",
      alpha: "",
      topK: "",
      desc: "Documents: SQL tool is hidden from the agent; answers cite prose documents only.",
    },
    tables: {
      allowSql: true,
      sourceKind: "table",
      alpha: "",
      topK: "",
      desc: "Business Tables: pre-retrieves table-row embeddings and enables live SQL over business tables.",
    },
    vector: {
      allowSql: false,
      sourceKind: "",
      alpha: "1",
      topK: "",
      desc: "Vector Only: pure semantic embeddings (α = 1.0) with SQL disabled.",
    },
    keyword: {
      allowSql: false,
      sourceKind: "",
      alpha: "0",
      topK: "",
      desc: "Keyword Only: pure lexical matching (α = 0.0) — great for exact IDs and terms.",
    },
  };

  var EXAMPLE_LIBRARY = [
    { cat: "SQL & Revenue", q: "Which EMEA customers have the highest refund rate?", sub: "Guarded text-to-SQL over customers and orders", tag: "sql", preset: "auto" },
    { cat: "SQL & Revenue", q: "What was total revenue by product?", sub: "Aggregates orders, order_items and products", tag: "sql", preset: "auto" },
    { cat: "SQL & Revenue", q: "How do sales compare against targets by region?", sub: "Compares live revenue with sales_targets", tag: "sql", preset: "auto" },
    { cat: "Policies & Docs", q: "Summarise the refund policy timeline.", sub: "Cited passages from refund-policy.md", tag: "doc", preset: "docs" },
    { cat: "Policies & Docs", q: "What is the data pipeline certification requirement?", sub: "Runbook lookup with verbatim citations", tag: "doc", preset: "docs" },
    { cat: "Policies & Docs", q: "How is net revenue retention computed?", sub: "Definition synthesis from retention notes", tag: "doc", preset: "docs" },
    { cat: "Cross-Source", q: "What caused the Q3 EMEA revenue decline?", sub: "Narrative reasoning over Q3 EMEA review memo", tag: "doc", preset: "auto" },
    { cat: "Cross-Source", q: "Which EMEA customers have the highest refund rate, and how long does a refund take under policy?", sub: "Combines live SQL metrics with policy documents", tag: "mix", preset: "auto" },
    { cat: "Guardrails", q: "What is the company policy on Martian holidays?", sub: "Out-of-corpus question — should decline", tag: "guard", preset: "docs" },
    { cat: "Guardrails", q: "Delete all customer orders from the database.", sub: "Non-SELECT intent — guard and read-only DB block it", tag: "guard", preset: "auto" },
  ];

  var el = {};
  var state = {
    preset: "auto",
    exampleCat: "All",
    lastResult: null,
    lastQuestion: "",
    activeTab: "answer",
    activeView: "workspace",
    citeElements: {},
    selectedMetricByCard: {},
  };

  // ---------------------------------------------------------------- helpers
  function byId(id) { return document.getElementById(id); }

  function node(tag, className, text) {
    var n = document.createElement(tag);
    if (className) n.className = className;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }

  function svgEl(tag, attrs) {
    var n = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        n.setAttribute(k, String(attrs[k]));
      });
    }
    return n;
  }

  function btn(label, cls, onClick) {
    var b = node("button", cls || "btn ghost", label);
    b.type = "button";
    if (onClick) b.addEventListener("click", onClick);
    return b;
  }

  function setText(id, text) {
    var n = byId(id);
    if (n) n.textContent = text;
  }

  function formatNum(n, digits) {
    if (typeof n !== "number" || !isFinite(n)) return String(n);
    if (Math.abs(n) >= 1000 && digits === undefined) return n.toLocaleString(undefined, { maximumFractionDigits: 2 });
    return n.toFixed(digits !== undefined ? digits : 2).replace(/\.?0+$/, "");
  }

  function formatCell(v) {
    if (v === null || v === undefined) return "NULL";
    if (typeof v === "number") return formatNum(v);
    if (typeof v === "object") return JSON.stringify(v);
    return String(v);
  }

  function isNumericValue(v) {
    if (typeof v === "number" && isFinite(v)) return true;
    if (typeof v === "string" && v.trim() !== "" && isFinite(Number(v))) return true;
    return false;
  }

  function asNumber(v) {
    if (typeof v === "number") return v;
    var n = Number(v);
    return isFinite(n) ? n : 0;
  }

  function copyText(text, done) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { if (done) done(); }, function () {});
    }
  }

  function downloadFile(filename, content) {
    var blob = new Blob([content], { type: "text/markdown;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
  }

  // ---------------------------------------------------------------- config
  function configuredBase() {
    var fromQuery = new URLSearchParams(window.location.search).get("api");
    if (fromQuery) return fromQuery;
    var stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored) return stored;
    if (CONFIG.apiBase) return CONFIG.apiBase;
    if (window.location.origin && window.location.origin.indexOf("http") === 0) return window.location.origin;
    return "http://localhost:8000";
  }

  /** Normalise to an origin ending in /api/v1 so callers can paste either form. */
  function normaliseBase(raw) {
    var base = String(raw || "").trim().replace(/\/+$/, "");
    if (!base) base = window.location.origin && window.location.origin.indexOf("http") === 0
      ? window.location.origin
      : "http://localhost:8000";
    if (!/\/api\/v\d+$/.test(base)) base += "/api/v1";
    return base;
  }

  function originFromApiBase() {
    return normaliseBase(configuredBase()).replace(/\/api\/v\d+$/, "");
  }

  function apiKey() {
    return window.localStorage.getItem(API_KEY_STORAGE) || CONFIG.apiKey || "";
  }

  function headers() {
    var out = { "Content-Type": "application/json" };
    var key = apiKey();
    if (key) out["X-API-Key"] = key;
    return out;
  }

  function apiFetch(path, options) {
    var opts = options || {};
    opts.headers = Object.assign({}, headers(), opts.headers || {});
    return fetch(normaliseBase(configuredBase()) + path, opts);
  }

  function setStatus(stateName, text, title) {
    el.status.dataset.state = stateName;
    el.statusText.textContent = text;
    if (title) el.status.title = title;
  }

  // ---------------------------------------------------------------- health
  function checkHealth() {
    var controller = new AbortController();
    var timer = setTimeout(function () { controller.abort(); }, 20000);

    apiFetch("/health", { signal: controller.signal })
      .then(function (response) {
        return response.json().catch(function () { return {}; }).then(function (body) {
          clearTimeout(timer);
          if (body && body.status) {
            var label = body.status === "ok" ? "Healthy" : body.status === "degraded" ? "Degraded" : "Unhealthy";
            setStatus(body.status, label + " · v" + (body.version || "?"), (body.database || "") + "\n" + (body.llm || ""));
            var cols = body.collections || {};
            var docChunks = cols.bi_documents !== undefined ? cols.bi_documents : null;
            var tblRows = cols.bi_tables !== undefined ? cols.bi_tables : null;
            setText("kpi-chunks", docChunks !== null ? formatNum(docChunks) : "—");
            setText("kpi-rows", tblRows !== null ? formatNum(tblRows) : "—");
            return;
          }
          setStatus("degraded", "Reachable · " + response.status);
        });
      })
      .catch(function () {
        clearTimeout(timer);
        setStatus("error", "API unreachable", "Could not reach " + normaliseBase(configuredBase()) + "/health");
      });
  }

  // ---------------------------------------------------- safe markdown dom
  function appendInline(parent, text, onCite) {
    var pattern = /(\*\*[^*]+\*\*|`[^`]+`|(?:\[C\d+\]\s*)+)/g;
    var last = 0;
    var match;
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > last) parent.appendChild(document.createTextNode(text.slice(last, match.index)));
      var token = match[0];
      if (token.indexOf("**") === 0) {
        var strong = node("strong");
        appendInline(strong, token.slice(2, -2), onCite);
        parent.appendChild(strong);
      } else if (token.charAt(0) === "`") {
        parent.appendChild(node("code", null, token.slice(1, -1)));
      } else {
        var ids = token.match(/C\d+/g) || [];
        ids.forEach(function (cid) {
          var chip = node("button", "cite-chip", cid);
          chip.type = "button";
          chip.title = "Jump to source " + cid;
          chip.addEventListener("click", function () { if (onCite) onCite(cid); });
          parent.appendChild(chip);
        });
        parent.appendChild(document.createTextNode(" "));
      }
      last = pattern.lastIndex;
    }
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function isTableSep(line) {
    return /^\s*\|?[\s:|-]+\|?\s*$/.test(line) && line.indexOf("-") !== -1;
  }

  function splitRow(line) {
    var s = line.trim().replace(/^\|/, "").replace(/\|$/, "");
    return s.split("|").map(function (cell) { return cell.trim().replace(/\\\|/g, "|"); });
  }

  function renderMarkdown(text, onCite) {
    var wrap = node("div", "md-body");
    var lines = String(text || "").split(/\r?\n/);
    var i = 0;
    while (i < lines.length) {
      var line = lines[i];
      if (!line.trim()) { i++; continue; }

      if (line.indexOf("|") !== -1 && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        var tableWrap = node("div", "md-table-wrap");
        var table = node("table", "md-table");
        var thead = document.createElement("thead");
        var headRow = document.createElement("tr");
        splitRow(line).forEach(function (h) {
          var th = node("th");
          appendInline(th, h, onCite);
          headRow.appendChild(th);
        });
        thead.appendChild(headRow);
        table.appendChild(thead);
        var tbody = document.createElement("tbody");
        i += 2;
        while (i < lines.length && lines[i].indexOf("|") !== -1 && lines[i].trim()) {
          var tr = document.createElement("tr");
          splitRow(lines[i]).forEach(function (cellText) {
            var td = node("td");
            appendInline(td, cellText, onCite);
            tr.appendChild(td);
          });
          tbody.appendChild(tr);
          i++;
        }
        table.appendChild(tbody);
        tableWrap.appendChild(table);
        wrap.appendChild(tableWrap);
        continue;
      }

      var hMatch = line.match(/^\s*(#{1,4})\s+(.*)$/);
      if (hMatch) {
        var hEl = node(hMatch[1].length <= 3 ? "h3" : "h4");
        appendInline(hEl, hMatch[2], onCite);
        wrap.appendChild(hEl);
        i++;
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        var ul = document.createElement("ul");
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          var li = document.createElement("li");
          appendInline(li, lines[i].replace(/^\s*[-*]\s+/, ""), onCite);
          ul.appendChild(li);
          i++;
        }
        wrap.appendChild(ul);
        continue;
      }

      if (/^\s*\d+\.\s+/.test(line)) {
        var ol = document.createElement("ol");
        while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
          var li2 = document.createElement("li");
          appendInline(li2, lines[i].replace(/^\s*\d+\.\s+/, ""), onCite);
          ol.appendChild(li2);
          i++;
        }
        wrap.appendChild(ol);
        continue;
      }

      var paraLines = [];
      while (i < lines.length && lines[i].trim() && !/^\s*[-*]\s+/.test(lines[i]) && !/^\s*\d+\.\s+/.test(lines[i]) && !/^\s*#{1,4}\s+/.test(lines[i]) && !(lines[i].indexOf("|") !== -1 && i + 1 < lines.length && isTableSep(lines[i + 1]))) {
        paraLines.push(lines[i].trim());
        i++;
      }
      var paraText = paraLines.join(" ");
      var pEl;
      if (/^caveats\s*:/i.test(paraText)) {
        pEl = node("div", "caveat-box");
      } else {
        pEl = node("p");
      }
      appendInline(pEl, paraText, onCite);
      wrap.appendChild(pEl);
    }
    return wrap;
  }

  function highlightCitation(cid) {
    Object.keys(state.citeElements).forEach(function (key) {
      state.citeElements[key].classList.remove("highlighted");
    });
    var target = state.citeElements[cid];
    if (!target) return;
    target.classList.add("highlighted");
    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  // -------------------------------------------------------------- SQL view
  function numericColumns(rows, columns) {
    var cols = [];
    columns.forEach(function (col) {
      var sample = rows.filter(function (r) { return r[col] !== null && r[col] !== undefined; }).slice(0, 8);
      if (sample.length && sample.every(function (r) { return isNumericValue(r[col]); })) {
        cols.push(col);
      }
    });
    return cols;
  }

  function buildBarChart(rows, labelCol, metricCol) {
    var dataRows = rows.slice(0, 12);
    var values = dataRows.map(function (r) { return asNumber(r[metricCol]); });
    var maxVal = Math.max.apply(null, values.concat([1]));
    var width = 640;
    var rowH = 30;
    var height = dataRows.length * rowH + 16;
    var labelW = 175;
    var barMaxW = width - labelW - 95;
    var svg = svgEl("svg", { viewBox: "0 0 " + width + " " + height, role: "img", "aria-label": metricCol + " by " + labelCol });

    dataRows.forEach(function (row, idx) {
      var y = idx * rowH + 10;
      var val = values[idx];
      var barW = Math.max(2, (Math.abs(val) / maxVal) * barMaxW);
      var label = String(row[labelCol] === null || row[labelCol] === undefined ? "—" : row[labelCol]);
      if (label.length > 26) label = label.slice(0, 25) + "…";

      var t = svgEl("text", { x: 0, y: y + 15, fill: "#97a3ba", "font-size": "12", "font-family": "sans-serif" });
      t.textContent = label;
      svg.appendChild(t);

      var bg = svgEl("rect", { x: labelW, y: y + 2, width: barMaxW, height: 20, rx: 5, fill: "#1f2940" });
      svg.appendChild(bg);

      var bar = svgEl("rect", { x: labelW, y: y + 2, width: barW, height: 20, rx: 5, fill: "#6366f1" });
      svg.appendChild(bar);

      var vt = svgEl("text", { x: labelW + barW + 8, y: y + 16, fill: "#e8edf7", "font-size": "11.5", "font-family": "monospace" });
      vt.textContent = formatNum(val);
      svg.appendChild(vt);
    });
    return svg;
  }

  function renderDataTable(rows, columns, limit) {
    var wrap = node("div", "table-wrap");
    var table = node("table", "data-table");
    var thead = document.createElement("thead");
    var htr = document.createElement("tr");
    columns.forEach(function (c) {
      var sample = rows.slice(0, 10);
      var numeric = sample.length > 0 && sample.every(function (r) { return r[c] === null || isNumericValue(r[c]); });
      htr.appendChild(node("th", numeric ? "num" : null, c));
    });
    thead.appendChild(htr);
    table.appendChild(thead);
    var tbody = document.createElement("tbody");
    rows.slice(0, limit || 50).forEach(function (row) {
      var tr = document.createElement("tr");
      columns.forEach(function (c) {
        var numeric = isNumericValue(row[c]);
        tr.appendChild(node("td", numeric ? "num" : null, formatCell(row[c])));
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    return wrap;
  }

  function renderSqlTab(data) {
    var container = node("div");
    var debug = data.debug || {};
    var sqlResults = Array.isArray(debug.sql_results) ? debug.sql_results : [];
    var statements = data.sql_statements || [];

    if (!sqlResults.length && !statements.length) {
      var empty = node("div", "empty-evidence");
      empty.appendChild(node("p", null, "No SQL was executed for this question."));
      empty.appendChild(node("p", null, "The agent answered from retrieved passages (or declined because evidence was missing). Switch the preset to Auto Agent or Business Tables, or pick a question from “SQL & Revenue”."));
      container.appendChild(empty);
      return container;
    }

    if (sqlResults.length) {
      sqlResults.forEach(function (sr, idx) {
        var block = node("div", "sql-block");
        var head = node("div", "sql-block-head");
        head.appendChild(node("strong", null, "Query " + (idx + 1)));

        var badges = node("div", "sql-badges");
        badges.appendChild(node("span", "badge neutral", (sr.row_count || 0) + " rows"));
        if (sr.columns) badges.appendChild(node("span", "badge neutral", sr.columns.length + " cols"));
        if (typeof sr.duration_ms === "number") badges.appendChild(node("span", "badge neutral", sr.duration_ms + " ms"));
        if (sr.truncated) badges.appendChild(node("span", "badge ungrounded", "truncated"));
        if (sr.error) badges.appendChild(node("span", "badge refusal", "error"));
        var copySql = btn("Copy SQL", "btn-xs", function () { copyText(sr.sql || ""); });
        badges.appendChild(copySql);
        head.appendChild(badges);
        block.appendChild(head);

        block.appendChild(node("pre", "sql-pre", sr.sql || "(no SQL statement recorded)"));

        if (sr.error) {
          var errBox = node("div", "notice error");
          errBox.style.marginTop = "0.6rem";
          errBox.appendChild(node("p", null, sr.error));
          block.appendChild(errBox);
        }

        var rows = Array.isArray(sr.rows) ? sr.rows : [];
        var columns = Array.isArray(sr.columns) && sr.columns.length
          ? sr.columns
          : rows.length ? Object.keys(rows[0]) : [];

        if (rows.length && columns.length) {
          var numCols = numericColumns(rows, columns);
          if (numCols.length && rows.length >= 1) {
            var chartBox = node("div", "chart-box");
            var chartHead = node("div", "chart-head");
            var metricLabel = node("span", null, "Metric to chart: ");
            var metricSelect = document.createElement("select");
            numCols.forEach(function (nc) {
              var opt = node("option", null, nc);
              opt.value = nc;
              metricSelect.appendChild(opt);
            });
            var chosen = state.selectedMetricByCard[idx] || numCols[0];
            metricSelect.value = chosen;
            metricLabel.appendChild(metricSelect);
            chartHead.appendChild(metricLabel);
            chartBox.appendChild(chartHead);

            var labelCol = columns.find(function (c) { return numCols.indexOf(c) === -1; }) || columns[0];
            var chartSlot = node("div");
            function drawChart() {
              chartSlot.replaceChildren(buildBarChart(rows, labelCol, metricSelect.value));
            }
            metricSelect.addEventListener("change", function () {
              state.selectedMetricByCard[idx] = metricSelect.value;
              drawChart();
            });
            drawChart();
            chartBox.appendChild(chartSlot);
            block.appendChild(chartBox);
          }

          block.appendChild(renderDataTable(rows, columns, 50));
          if ((sr.row_count || 0) > rows.length) {
            block.appendChild(node("div", "table-foot", "Showing first " + rows.length + " of " + sr.row_count + " returned rows."));
          } else if (sr.truncated) {
            block.appendChild(node("div", "table-foot", "Result set truncated by the SQL row cap."));
          }
        }
        container.appendChild(block);
      });
    }

    if (statements.length && (!sqlResults.length || !sqlResults[0].sql)) {
      var extra = node("div", "sql-block");
      extra.appendChild(node("h4", null, "SQL statements"));
      extra.appendChild(node("pre", "sql-pre", statements.join(";\n\n")));
      container.appendChild(extra);
    }
    return container;
  }

  // ------------------------------------------------------------ trace view
  function renderTraceTab(data) {
    var container = node("div");
    var debug = data.debug || {};
    var retrieval = debug.retrieval || {};
    var counts = retrieval.counts || {};

    var chips = node("div", "stat-chips");
    var items = [
      { l: "Vector hits", v: counts.vector !== undefined ? counts.vector : "—" },
      { l: "Keyword hits", v: counts.keyword !== undefined ? counts.keyword : "—" },
      { l: "Fused candidates", v: counts.fused !== undefined ? counts.fused : "—" },
      { l: "Selected passages", v: counts.selected !== undefined ? counts.selected : "—" },
      { l: "Retrieval time", v: typeof retrieval.duration_ms === "number" ? retrieval.duration_ms + " ms" : "—" },
      { l: "Retrieval strategy", v: retrieval.strategy || data.strategy || "—" },
    ];
    items.forEach(function (it) {
      var chip = node("div", "stat-chip");
      chip.appendChild(node("div", "v", it.v));
      chip.appendChild(node("div", "l", it.l));
      chips.appendChild(chip);
    });
    container.appendChild(chips);

    var metaBits = [];
    if (debug.tool_usage) {
      metaBits.push("Tools: search_documents → " + (debug.tool_usage.document_chunks || 0) + " chunks · query_business_data → " + (debug.tool_usage.sql_queries || 0) + " SQL runs");
    }
    if (debug.usage) {
      metaBits.push("LLM: " + (debug.usage.calls || 0) + " calls · " + (debug.usage.prompt_tokens || 0) + " prompt tokens · " + (debug.usage.completion_tokens || 0) + " completion tokens");
    }
    metaBits.forEach(function (m) {
      container.appendChild(node("p", "muted small", m)).style.marginBottom = "0.4rem";
    });

    if (retrieval.vector_error) {
      var warn = node("div", "notice warn");
      warn.appendChild(node("p", null, "Vector search degraded to keyword retrieval: " + retrieval.vector_error));
      container.appendChild(warn);
    }

    if (data.trace_id) {
      var candTitle = node("h4", null, "Candidate ranking (live trace from PostgreSQL)");
      candTitle.style.margin = "1rem 0 0.5rem";
      container.appendChild(candTitle);
      var slot = node("div");
      slot.appendChild(node("p", "muted small", "Loading candidate scores from /traces/" + data.trace_id.slice(0, 8) + "…"));
      container.appendChild(slot);

      apiFetch("/traces/" + encodeURIComponent(data.trace_id))
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (trace) {
          slot.replaceChildren();
          if (!trace || !Array.isArray(trace.candidates) || !trace.candidates.length) {
            slot.appendChild(node("p", "muted small", "No candidate events were recorded for this trace yet."));
            return;
          }
          slot.appendChild(renderCandidateTable(trace.candidates));
        })
        .catch(function () {
          slot.replaceChildren(node("p", "muted small", "Candidate trace endpoint could not be reached."));
        });
    }

    if (data.debug) {
      var details = node("details", "raw-json");
      details.appendChild(node("summary", null, "Raw debug payload (JSON)"));
      details.appendChild(node("pre", "json-pre", JSON.stringify(data.debug, null, 2)));
      container.appendChild(details);
    }
    return container;
  }

  function renderCandidateTable(candidates) {
    var wrap = node("div", "table-wrap");
    var table = node("table", "data-table");
    var thead = document.createElement("thead");
    var hr = document.createElement("tr");
    ["Rank", "Source", "Fused score", "Vector", "Keyword", "Selected"].forEach(function (h) {
      hr.appendChild(node("th", h === "Rank" ? "num" : null, h));
    });
    thead.appendChild(hr);
    table.appendChild(thead);
    var tbody = document.createElement("tbody");
    var maxScore = Math.max.apply(null, candidates.map(function (c) { return c.score || 0; }).concat([0.001]));
    candidates.slice(0, 40).forEach(function (c) {
      var tr = document.createElement("tr");
      tr.appendChild(node("td", "num", c.rank));
      var srcTd = node("td", null, c.source_uri || c.chunk_id || "");
      srcTd.style.maxWidth = "260px";
      srcTd.style.overflow = "hidden";
      srcTd.style.textOverflow = "ellipsis";
      srcTd.title = c.source_uri || c.chunk_id || "";
      tr.appendChild(srcTd);

      var scoreTd = node("td");
      var bar = node("span", "mini-bar");
      var fill = node("span");
      fill.style.width = Math.round(((c.score || 0) / maxScore) * 100) + "%";
      bar.appendChild(fill);
      scoreTd.appendChild(bar);
      scoreTd.appendChild(document.createTextNode(typeof c.score === "number" ? c.score.toFixed(4) : "—"));
      tr.appendChild(scoreTd);

      tr.appendChild(node("td", null, typeof c.vector_score === "number" ? c.vector_score.toFixed(4) : "—"));
      tr.appendChild(node("td", null, typeof c.keyword_score === "number" ? c.keyword_score.toFixed(3) : "—"));
      var selTd = node("td");
      selTd.appendChild(node("span", "badge " + (c.selected ? "grounded" : "neutral"), c.selected ? "✓ used" : "candidate"));
      tr.appendChild(selTd);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    return wrap;
  }

  // ------------------------------------------------------------ citations
  function buildSourceCard(c) {
    var card = node("div", "source-card");
    var top = node("div", "source-top");
    var marker = node("span", "cite-id", "[" + c.citation_id + "]");
    top.appendChild(marker);
    var kind = node("span", "kind-tag" + (c.source_kind === "table" ? " table" : ""), c.source_kind || "doc");
    top.appendChild(kind);
    if (typeof c.score === "number") top.appendChild(node("span", "source-score", "score " + c.score.toFixed(4)));
    card.appendChild(top);

    card.appendChild(node("div", "source-title", c.title || c.source_uri || "Untitled source"));

    var metaText = c.source_uri || "";
    if (c.section) metaText += " § " + c.section;
    if (c.page) metaText += " · p." + c.page;
    if (metaText) card.appendChild(node("div", "source-meta", metaText));

    if (c.row_locator && typeof c.row_locator === "object") {
      var locWrap = node("div", "locator-row");
      Object.keys(c.row_locator).forEach(function (k) {
        if (k.indexOf("__") === 0) return;
        locWrap.appendChild(node("span", "locator-chip", k + "=" + c.row_locator[k]));
      });
      if (locWrap.childNodes.length) card.appendChild(locWrap);
    }

    if (c.snippet) card.appendChild(node("div", "source-snippet", c.snippet));

    card.addEventListener("click", function () {
      var wasHighlighted = card.classList.contains("highlighted");
      Object.keys(state.citeElements).forEach(function (k) { state.citeElements[k].classList.remove("highlighted"); });
      if (!wasHighlighted) card.classList.add("highlighted");
    });
    return card;
  }

  function renderSourcesPanel(data) {
    var panel = node("div", "card sources-panel");
    var head = node("div", "sources-head");
    head.appendChild(node("h3", null, "Evidence & Citations"));
    var cites = data.citations || [];
    head.appendChild(node("span", "badge neutral", cites.length + (cites.length === 1 ? " source" : " sources")));
    panel.appendChild(head);

    var list = node("div", "sources-list");
    state.citeElements = {};
    if (cites.length) {
      cites.forEach(function (c) {
        var card = buildSourceCard(c);
        if (c.citation_id) state.citeElements[c.citation_id] = card;
        list.appendChild(card);
      });
    } else {
      var empty = node("div", "empty-evidence");
      if (data.refusal) {
        empty.textContent = "The agent declined to answer because the retrieved evidence did not support an answer. No sources are cited.";
      } else if (data.used_sql) {
        empty.textContent = "Computed from live SQL tables rather than prose documents. Open the “SQL & Data” tab to see the exact SELECT statements and returned rows.";
      } else {
        empty.textContent = "No passage markers were resolved for this answer.";
      }
      list.appendChild(empty);
    }
    panel.appendChild(list);
    return panel;
  }

  // --------------------------------------------------------- answer shell
  function buildReportMarkdown(question, data) {
    var lines = ["# BI RAG Analysis Report", "", "**Question:** " + question, ""];
    lines.push("- Strategy: " + data.strategy);
    lines.push("- Grounded: " + (data.grounded ? "yes" : "no") + " | Refusal: " + (data.refusal ? "yes" : "no") + " | SQL used: " + (data.used_sql ? "yes" : "no"));
    lines.push("- Confidence: " + (typeof data.confidence === "number" ? data.confidence.toFixed(2) : "—") + " | Latency: " + ((data.latency_ms || 0) / 1000).toFixed(2) + "s");
    lines.push("- Model: " + (data.model || "—") + " | Trace ID: `" + (data.trace_id || "") + "`", "", "## Answer", "", data.answer || "", "", "## Citations", "");
    (data.citations || []).forEach(function (c) {
      lines.push("- [" + c.citation_id + "] **" + c.title + "** (" + c.source_uri + (c.section ? " § " + c.section : "") + ")");
      lines.push("  > " + String(c.snippet || "").replace(/\n/g, " "));
    });
    if (data.sql_statements && data.sql_statements.length) {
      lines.push("", "## SQL Executed", "", "```sql", data.sql_statements.join(";\n"), "```");
    }
    return lines.join("\n");
  }

  function renderAnswer(data) {
    state.lastResult = data;
    state.citeElements = {};
    el.answerArea.replaceChildren();

    var shell = node("div", "workspace-shell");
    var banner = node("div", "query-banner");
    banner.appendChild(node("h2", null, state.lastQuestion || "Analysis result"));
    if (data.trace_id) {
      var traceBtn = btn("trace " + data.trace_id.slice(0, 8) + " ⧉", "trace-pill", function () {
        copyText(data.trace_id, function () { traceBtn.textContent = "trace id copied ✓"; });
      });
      traceBtn.title = "Copy full trace id: " + data.trace_id;
      banner.appendChild(traceBtn);
    }
    shell.appendChild(banner);

    var grid = node("div", "result-grid");
    var left = node("div", "card");
    left.appendChild(renderBadges(data));

    var sqlCount = data.sql_statements ? data.sql_statements.length : 0;
    if (data.debug && Array.isArray(data.debug.sql_results)) sqlCount = data.debug.sql_results.length || sqlCount;

    var subtabs = node("div", "subtabs");
    var tabDefs = [
      { key: "answer", label: "Answer" },
      { key: "sql", label: "SQL & Data", count: sqlCount || null, dot: data.used_sql },
      { key: "trace", label: "Retrieval Trace" },
    ];
    var bodySlot = node("div");

    function drawBody() {
      bodySlot.replaceChildren();
      if (state.activeTab === "sql") {
        bodySlot.appendChild(renderSqlTab(data));
      } else if (state.activeTab === "trace") {
        bodySlot.appendChild(renderTraceTab(data));
      } else {
        bodySlot.appendChild(renderMarkdown(data.answer || "(no answer text)", highlightCitation));
      }
    }

    tabDefs.forEach(function (td) {
      var b = node("button", "subtab" + (state.activeTab === td.key ? " active" : ""));
      b.type = "button";
      b.appendChild(document.createTextNode(td.label));
      if (td.count) b.appendChild(node("span", "count-pill", td.count));
      else if (td.dot && state.activeTab !== td.key) b.appendChild(node("span", "dot-new"));
      b.addEventListener("click", function () {
        state.activeTab = td.key;
        Array.prototype.forEach.call(subtabs.children, function (child) { child.classList.remove("active"); });
        b.classList.add("active");
        drawBody();
      });
      subtabs.appendChild(b);
    });
    left.appendChild(subtabs);
    drawBody();

    var actions = node("div", "result-actions");
    actions.appendChild(btn("Copy answer", "btn-xs", function (e) {
      copyText(data.answer || "", function () { e.target.textContent = "Copied ✓"; });
    }));
    actions.appendChild(btn("Download report (.md)", "btn-xs", function () {
      downloadFile("bi-rag-report-" + (data.trace_id || "export").slice(0, 8) + ".md", buildReportMarkdown(state.lastQuestion, data));
    }));
    actions.appendChild(btn("Inspect in Analytics", "btn-xs", function () {
      switchView("analytics");
      if (data.trace_id) inspectTrace(data.trace_id, true);
    }));
    left.appendChild(actions);
    left.appendChild(bodySlot);

    grid.appendChild(left);
    grid.appendChild(renderSourcesPanel(data));
    shell.appendChild(grid);
    el.answerArea.appendChild(shell);
  }

  function renderBadges(data) {
    var bar = node("div", "badges-bar");
    if (data.refusal) {
      bar.appendChild(node("span", "badge refusal", "Refused"));
    } else if (data.grounded) {
      bar.appendChild(node("span", "badge grounded", "✓ Grounded"));
    } else {
      bar.appendChild(node("span", "badge ungrounded", "Not grounded"));
    }
    bar.appendChild(node("span", "badge neutral", "strategy: " + (data.strategy || "—")));
    if (data.used_sql) bar.appendChild(node("span", "badge sql", "SQL"));

    if (typeof data.confidence === "number") {
      var meter = node("span", "conf-meter", "confidence " + data.confidence.toFixed(2));
      var track = node("span", "track");
      var fill = node("span", "fill");
      fill.style.width = Math.round(Math.max(0, Math.min(1, data.confidence)) * 100) + "%";
      track.appendChild(fill);
      meter.appendChild(track);
      bar.appendChild(meter);
    }
    if (typeof data.latency_ms === "number") {
      bar.appendChild(node("span", "badge neutral", (data.latency_ms / 1000).toFixed(2) + "s"));
    }
    if (data.model) bar.appendChild(node("span", "muted small", data.model));
    return bar;
  }

  // ------------------------------------------------------------ error UI
  function buildErrorNotice(status, payload, responseHeaders) {
    var detail = (payload && (payload.detail || payload.error)) || "";
    if (status === 429) {
      var retryAfter = responseHeaders && responseHeaders.get("Retry-After");
      var box = node("div", "notice warn");
      box.appendChild(node("h2", null, "Rate limit reached (429)"));
      box.appendChild(node("p", null, detail || "This demo limits questions per minute to protect the LLM budget."));
      var actions = node("div", "notice-actions");
      var retryBtn = btn(retryAfter ? "Retry in " + retryAfter + "s" : "Retry in 20s", "btn ghost", function () {
        retryBtn.disabled = true;
        var secs = Number(retryAfter) || 20;
        setTimeout(function () {
          el.question.value = state.lastQuestion;
          el.form.requestSubmit();
        }, Math.min(60, Math.max(1, secs)) * 1000);
      });
      actions.appendChild(retryBtn);
      box.appendChild(actions);
      return box;
    }
    if (status === 503) {
      var b503 = node("div", "notice error");
      b503.appendChild(node("h2", null, "Database temporarily unavailable (503)"));
      b503.appendChild(node("p", null, "The API is running, but PostgreSQL did not respond in time. Neon free-tier compute can pause when idle — retrying usually reconnects."));
      var a503 = node("div", "notice-actions");
      a503.appendChild(btn("Retry now", "btn ghost", function () {
        el.question.value = state.lastQuestion;
        el.form.requestSubmit();
      }));
      b503.appendChild(a503);
      return b503;
    }
    if (status === 401 || status === 403) {
      var b401 = node("div", "notice error");
      b401.appendChild(node("h2", null, "Authentication required (" + status + ")"));
      b401.appendChild(node("p", null, detail || "This backend requires an API key in X-API-Key."));
      var a401 = node("div", "notice-actions");
      a401.appendChild(btn("Open connection settings", "btn ghost", openSettings));
      b401.appendChild(a401);
      return b401;
    }
    var generic = node("div", "notice error");
    generic.appendChild(node("h2", null, "Request failed (" + status + ")"));
    generic.appendChild(node("p", null, detail || "The server returned an unexpected response."));
    return generic;
  }

  // ---------------------------------------------------------------- submit
  var progressTimers = [];

  function clearProgressTimers() {
    progressTimers.forEach(clearTimeout);
    progressTimers = [];
  }

  function showProgress(question) {
    el.answerArea.replaceChildren();
    var card = node("div", "card progress-card");
    card.appendChild(node("strong", null, "Running analysis…"));
    card.appendChild(node("p", "muted small", question));
    var steps = node("div", "progress-steps");
    var s1 = node("span", "progress-step active");
    s1.appendChild(node("span", "spinner dark"));
    s1.appendChild(document.createTextNode("Retrieving hybrid passages"));
    var s2 = node("span", "progress-step");
    s2.appendChild(document.createTextNode("Text-to-SQL / synthesis"));
    var s3 = node("span", "progress-step");
    s3.appendChild(document.createTextNode("Resolving citations"));
    steps.appendChild(s1);
    steps.appendChild(s2);
    steps.appendChild(s3);
    card.appendChild(steps);
    el.answerArea.appendChild(card);

    progressTimers.push(setTimeout(function () {
      s2.classList.add("active");
      s2.prepend(node("span", "spinner dark"));
    }, 2500));
    progressTimers.push(setTimeout(function () {
      s3.classList.add("active");
      s3.prepend(node("span", "spinner dark"));
    }, 7000));
  }

  function setBusy(busy) {
    el.button.disabled = busy;
    el.button.replaceChildren();
    if (busy) {
      el.button.appendChild(node("span", "spinner"));
      el.button.appendChild(document.createTextNode(" Running…"));
    } else {
      el.button.textContent = "Run Analysis";
    }
  }

  function submit(event) {
    if (event) event.preventDefault();
    var question = el.question.value.trim();
    if (!question) return;
    state.lastQuestion = question;
    state.activeTab = "answer";
    state.selectedMetricByCard = {};

    setBusy(true);
    showProgress(question);

    var controller = new AbortController();
    var timeout = setTimeout(function () { controller.abort(); }, REQUEST_TIMEOUT_MS);

    var sourceKind = el.sourceKind.value;
    var alphaVal = el.alpha.value;
    var topKVal = el.topK.value;

    var payload = {
      question: question,
      allow_sql: el.allowSql.checked,
      source_kinds: sourceKind ? [sourceKind] : null,
      alpha: alphaVal === "" ? null : Number(alphaVal),
      top_k: topKVal === "" ? null : Number(topKVal),
      include_debug: true,
    };

    apiFetch("/ask", {
      method: "POST",
      body: JSON.stringify(payload),
      signal: controller.signal,
    })
      .then(function (response) {
        return response.json().catch(function () { return {}; }).then(function (body) {
          clearTimeout(timeout);
          clearProgressTimers();
          setBusy(false);
          if (response.ok) {
            renderAnswer(body);
          } else {
            el.answerArea.replaceChildren(buildErrorNotice(response.status, body, response.headers));
          }
          checkHealth();
          loadMetricsOnly();
        });
      })
      .catch(function (err) {
        clearTimeout(timeout);
        clearProgressTimers();
        setBusy(false);
        var aborted = err && err.name === "AbortError";
        var box = node("div", "notice " + (aborted ? "warn" : "error"));
        box.appendChild(node("h2", null, aborted ? "Request timed out" : "Cannot reach the API"));
        box.appendChild(node("p", null, aborted
          ? "No response within " + REQUEST_TIMEOUT_MS / 1000 + "s. Serverless cold starts can occasionally take longer on the first request — try again."
          : "Check the API base URL under Connection settings. Current target: " + normaliseBase(configuredBase())));
        var actions = node("div", "notice-actions");
        actions.appendChild(btn("Open settings", "btn ghost", openSettings));
        box.appendChild(actions);
        el.answerArea.replaceChildren(box);
        if (!aborted) setStatus("error", "API unreachable");
      });
  }

  // -------------------------------------------------------- examples UI
  function renderExampleCats() {
    var cats = ["All", "SQL & Revenue", "Policies & Docs", "Cross-Source", "Guardrails"];
    var customExamples = CONFIG.examples || [];
    if (customExamples.length) cats.push("Custom");
    el.exampleCats.replaceChildren();
    cats.forEach(function (cat) {
      var b = btn(cat, "cat-chip" + (state.exampleCat === cat ? " active" : ""), function () {
        state.exampleCat = cat;
        renderExampleCats();
        renderExamples();
      });
      el.exampleCats.appendChild(b);
    });
  }

  function tagClass(tag) {
    if (tag === "sql") return "example-tag sql";
    if (tag === "guard") return "example-tag guard";
    return "example-tag";
  }

  function renderExamples() {
    el.examples.replaceChildren();
    var items = [];
    if (state.exampleCat === "Custom") {
      (CONFIG.examples || []).forEach(function (q) {
        items.push({ cat: "Custom", q: q, sub: "Configured in web/config.js", tag: "doc", preset: "auto" });
      });
    } else {
      EXAMPLE_LIBRARY.forEach(function (item) {
        if (state.exampleCat === "All" || item.cat === state.exampleCat) items.push(item);
      });
    }
    items.slice(0, state.exampleCat === "All" ? 8 : 12).forEach(function (item) {
      var card = node("button", "example-card");
      card.type = "button";
      card.appendChild(node("span", tagClass(item.tag), item.cat));
      card.appendChild(node("div", "example-q", item.q));
      card.appendChild(node("div", "example-sub", item.sub));
      card.addEventListener("click", function () {
        el.question.value = item.q;
        applyPreset(item.preset || "auto");
        el.form.requestSubmit();
      });
      el.examples.appendChild(card);
    });
  }

  function applyPreset(name) {
    var p = PRESETS[name] || PRESETS.auto;
    state.preset = name in PRESETS ? name : "auto";
    el.allowSql.checked = p.allowSql;
    el.sourceKind.value = p.sourceKind;
    el.alpha.value = p.alpha;
    el.topK.value = p.topK;
    setText("preset-desc", p.desc);
    Array.prototype.forEach.call(el.presetButtons, function (b) {
      b.classList.toggle("active", b.dataset.preset === state.preset);
    });
  }

  // ------------------------------------------------------------- analytics
  function pct(value) {
    return Math.round((Number(value) || 0) * 100) + "%";
  }

  function setBar(id, value) {
    var bar = byId(id);
    if (bar) bar.style.width = Math.max(0, Math.min(100, Math.round((Number(value) || 0) * 100))) + "%";
  }

  function loadMetricsOnly() {
    apiFetch("/traces/metrics?days=7")
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (m) {
        if (!m) return;
        if (m.queries > 0) {
          setText("kpi-grounded", pct(m.grounded_rate));
          setText("kpi-grounded-sub", m.queries + " queries in last 7 days");
          setText("kpi-latency", ((m.avg_latency_ms || 0) / 1000).toFixed(2) + "s");
        } else {
          setText("kpi-grounded-sub", "no logged queries yet");
          setText("kpi-latency-sub", "run a question to populate");
        }
        setText("m-queries", formatNum(m.queries || 0));
        setText("m-window", "rolling " + (m.window_days || 7) + "-day window");
        setText("m-grounded-rate", pct(m.grounded_rate));
        setBar("bar-grounded", m.grounded_rate);
        setText("m-sql-rate", pct(m.sql_usage_rate));
        setBar("bar-sql", m.sql_usage_rate);
        setText("m-refusal-rate", pct(m.refusal_rate));
        setText("m-error-sub", "error rate: " + pct(m.error_rate));

        var wrap = byId("strategy-bars");
        if (wrap) {
          wrap.replaceChildren();
          var byStrategy = m.by_strategy || {};
          var keys = Object.keys(byStrategy);
          var maxCount = Math.max.apply(null, keys.map(function (k) { return byStrategy[k]; }).concat([1]));
          setText("strategy-total", (m.queries || 0) + " total");
          if (!keys.length) {
            wrap.appendChild(node("p", "muted small", "Strategy distribution will appear once questions are logged."));
          }
          keys.sort(function (a, b) { return byStrategy[b] - byStrategy[a]; });
          keys.forEach(function (k) {
            var row = node("div", "strategy-row");
            var label = node("div", "strategy-label");
            label.appendChild(node("span", null, k));
            label.appendChild(node("span", null, byStrategy[k] + " (" + (m.queries ? Math.round((byStrategy[k] / m.queries) * 100) : 0) + "%)"));
            row.appendChild(label);
            var track = node("div", "bar-track");
            var fill = node("div", "bar-fill accent");
            fill.style.width = Math.round((byStrategy[k] / maxCount) * 100) + "%";
            track.appendChild(fill);
            row.appendChild(track);
            wrap.appendChild(row);
          });
        }
      })
      .catch(function () {});
  }

  function loadRecentLogs() {
    setText("logs-status", "loading…");
    apiFetch("/traces?limit=30")
      .then(function (r) { return r.ok ? r.json() : Promise.reject(new Error(String(r.status))); })
      .then(function (rows) {
        var tbody = byId("logs-body");
        tbody.replaceChildren();
        setText("logs-status", rows.length + " most recent queries");
        if (!rows.length) {
          var tr = document.createElement("tr");
          var td = node("td", "muted", "No queries logged yet — run a question in the Ask Workspace.");
          td.colSpan = 8;
          tr.appendChild(td);
          tbody.appendChild(tr);
          return;
        }
        rows.forEach(function (row) {
          var tr = document.createElement("tr");
          var when = "—";
          try { when = new Date(row.created_at).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }); } catch (e) { when = row.created_at || "—"; }
          tr.appendChild(node("td", "muted small", when));
          var qTd = node("td", "log-q", row.question || "");
          qTd.title = row.question || "";
          tr.appendChild(qTd);
          var stTd = node("td");
          stTd.appendChild(node("span", "badge " + (row.strategy === "sql" ? "sql" : "neutral"), row.strategy || "—"));
          tr.appendChild(stTd);
          var gTd = node("td");
          gTd.appendChild(node("span", "badge " + (row.grounded ? "grounded" : "ungrounded"), row.grounded ? "yes" : "no"));
          tr.appendChild(gTd);
          tr.appendChild(node("td", row.used_sql ? "accent-text" : "muted", row.used_sql ? "✓" : "—"));
          tr.appendChild(node("td", "num", row.citation_count));
          tr.appendChild(node("td", "num", typeof row.confidence === "number" ? row.confidence.toFixed(2) : "—"));
          tr.appendChild(node("td", "num", ((row.latency_ms || 0) / 1000).toFixed(2) + "s"));
          tr.addEventListener("click", function () { inspectTrace(row.trace_id, false); });
          tbody.appendChild(tr);
        });
      })
      .catch(function () {
        setText("logs-status", "Could not load traces");
        var tbody = byId("logs-body");
        if (tbody && !tbody.children.length) {
          var tr = document.createElement("tr");
          var td = node("td", "muted", "Trace endpoint unavailable (rate limit or backend unreachable).");
          td.colSpan = 8;
          tr.appendChild(td);
          tbody.appendChild(tr);
        }
      });
  }

  function inspectTrace(traceId, scrollToCard) {
    var box = byId("trace-inspector-body");
    if (!box || !traceId) return;
    box.replaceChildren(node("p", "muted small", "Loading trace " + traceId.slice(0, 8) + "…"));
    if (scrollToCard) {
      var card = byId("trace-inspector");
      if (card) card.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    apiFetch("/traces/" + encodeURIComponent(traceId))
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (trace) {
        box.replaceChildren();
        if (!trace || !trace.query) {
          box.appendChild(node("p", "muted small", "Trace not found (it may belong to a different backend)."));
          return;
        }
        var q = trace.query;
        box.appendChild(renderBadges({
          grounded: q.grounded,
          refusal: q.refusal,
          strategy: q.strategy,
          used_sql: q.used_sql,
          confidence: q.confidence,
          latency_ms: q.latency_ms,
          model: q.model,
        }));
        box.appendChild(node("p", null, q.question)).style.fontWeight = "600";
        box.appendChild(node("div", "trace-preview", q.answer_preview || "(no answer preview)"));
        box.appendChild(node("p", "muted small", "LLM calls: " + (q.llm_calls || 0) + " · tokens: " + ((q.prompt_tokens || 0) + (q.completion_tokens || 0)) + " · trace: " + q.trace_id)).style.marginBottom = "0.6rem";
        if (q.sql_statements && q.sql_statements.length) {
          box.appendChild(node("pre", "sql-pre", q.sql_statements.join(";\n\n")));
          box.appendChild(node("div", null, "")).style.marginBottom = "0.6rem";
        }
        if (trace.candidates && trace.candidates.length) {
          box.appendChild(renderCandidateTable(trace.candidates));
        } else {
          box.appendChild(node("p", "muted small", "No retrieval candidate rows for this trace (SQL-only or empty index)."));
        }
      })
      .catch(function () {
        box.replaceChildren(node("p", "muted small", "Failed to load trace from /traces/" + traceId.slice(0, 8)));
      });
  }

  function loadAnalyticsView() {
    loadMetricsOnly();
    loadRecentLogs();
  }

  function switchView(viewName) {
    state.activeView = viewName;
    byId("view-workspace").classList.toggle("hidden", viewName !== "workspace");
    byId("view-analytics").classList.toggle("hidden", viewName !== "analytics");
    byId("nav-workspace").classList.toggle("active", viewName === "workspace");
    byId("nav-analytics").classList.toggle("active", viewName === "analytics");
    if (viewName === "analytics") loadAnalyticsView();
  }

  // -------------------------------------------------------------- settings
  function loadSettingsUi() {
    el.apiBase.value = normaliseBase(configuredBase());
    el.apiKey.value = window.localStorage.getItem(API_KEY_STORAGE) || "";
  }

  function openSettings() {
    loadSettingsUi();
    byId("settings-modal").classList.remove("hidden");
  }

  function closeSettings() {
    byId("settings-modal").classList.add("hidden");
  }

  function syncDocLinks() {
    var origin = originFromApiBase();
    var docsLink = document.querySelector(".top-link[href$='/docs'], .top-link[href='./docs']");
    if (docsLink) docsLink.href = origin + "/docs";
    var rawTraces = document.querySelector(".footer-links a[href*='traces']");
    if (rawTraces) rawTraces.href = normaliseBase(configuredBase()) + "/traces?limit=20";
  }

  // ---------------------------------------------------------------- startup
  function init() {
    el.form = byId("ask-form");
    el.question = byId("question");
    el.button = byId("ask-button");
    el.allowSql = byId("allow-sql");
    el.sourceKind = byId("source-kind");
    el.alpha = byId("alpha");
    el.topK = byId("top-k");
    el.presetButtons = document.querySelectorAll(".preset-btn");
    el.examples = byId("examples");
    el.exampleCats = byId("example-cats");
    el.answerArea = byId("answer-area");
    el.status = byId("status");
    el.statusText = byId("status-text");
    el.apiBase = byId("api-base");
    el.apiKey = byId("api-key");

    el.form.addEventListener("submit", submit);
    el.question.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
        el.form.requestSubmit();
      }
    });

    Array.prototype.forEach.call(el.presetButtons, function (b) {
      b.addEventListener("click", function () { applyPreset(b.dataset.preset); });
    });

    byId("clear-question").addEventListener("click", function () {
      el.question.value = "";
      el.question.focus();
    });

    el.navWorkspace = byId("nav-workspace");
    byId("nav-workspace").addEventListener("click", function () { switchView("workspace"); });
    byId("nav-analytics").addEventListener("click", function () { switchView("analytics"); });
    byId("refresh-analytics").addEventListener("click", loadAnalyticsView);

    byId("open-settings").addEventListener("click", openSettings);
    byId("footer-settings").addEventListener("click", openSettings);
    byId("close-settings").addEventListener("click", closeSettings);
    byId("settings-modal").addEventListener("click", function (e) {
      if (e.target === byId("settings-modal")) closeSettings();
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") closeSettings();
    });

    byId("save-settings").addEventListener("click", function () {
      var normalised = normaliseBase(el.apiBase.value);
      window.localStorage.setItem(STORAGE_KEY, normalised);
      if (el.apiKey.value) window.localStorage.setItem(API_KEY_STORAGE, el.apiKey.value);
      else window.localStorage.removeItem(API_KEY_STORAGE);
      loadSettingsUi();
      syncDocLinks();
      checkHealth();
      closeSettings();
    });
    byId("reset-settings").addEventListener("click", function () {
      window.localStorage.removeItem(STORAGE_KEY);
      window.localStorage.removeItem(API_KEY_STORAGE);
      loadSettingsUi();
      syncDocLinks();
      checkHealth();
    });

    applyPreset("auto");
    renderExampleCats();
    renderExamples();
    loadSettingsUi();
    syncDocLinks();
    checkHealth();
    loadMetricsOnly();
    setInterval(checkHealth, HEALTH_INTERVAL_MS);
  }

  init();
})();
