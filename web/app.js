/**
 * BI RAG Agent demo client.
 *
 * Deliberately dependency-free and build-free so `web/` can be published to
 * GitHub Pages as-is. All values coming back from the API are inserted with
 * `textContent` / `createTextNode` rather than innerHTML: answers quote ingested
 * documents, so treating them as markup would be an XSS hole.
 */
(function () {
  "use strict";

  var CONFIG = window.BI_RAG_CONFIG || {};
  var STORAGE_KEY = "bi-rag.api-base";
  var API_KEY_STORAGE = "bi-rag.api-key";
  var HEALTH_INTERVAL_MS = 60000;
  var WAKING_AFTER_MS = 6000;
  var REQUEST_TIMEOUT_MS = 120000;

  var el = {
    form: document.getElementById("ask-form"),
    question: document.getElementById("question"),
    button: document.getElementById("ask-button"),
    debugToggle: document.getElementById("include-debug"),
    examples: document.getElementById("examples"),
    answerArea: document.getElementById("answer-area"),
    status: document.getElementById("status"),
    statusText: document.getElementById("status-text"),
    apiBase: document.getElementById("api-base"),
    saveSettings: document.getElementById("save-settings"),
    resetSettings: document.getElementById("reset-settings"),
  };

  // ---------------------------------------------------------------- config
  function configuredBase() {
    var fromQuery = new URLSearchParams(window.location.search).get("api");
    if (fromQuery) return fromQuery;
    var stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored) return stored;
    return CONFIG.apiBase || "http://localhost:8000";
  }

  /** Normalise to an origin ending in /api/v1 so callers can paste either form. */
  function normaliseBase(raw) {
    var base = String(raw || "").trim().replace(/\/+$/, "");
    if (!base) return "http://localhost:8000/api/v1";
    if (!/\/api\/v\d+$/.test(base)) base += "/api/v1";
    return base;
  }

  function apiKey() {
    return (
      window.localStorage.getItem(API_KEY_STORAGE) ||
      CONFIG.apiKey ||
      ""
    );
  }

  function headers() {
    var out = { "Content-Type": "application/json" };
    var key = apiKey();
    if (key) out["X-API-Key"] = key;
    return out;
  }

  // ----------------------------------------------------------------- dom
  function clear() {
    el.answerArea.replaceChildren();
  }

  function node(tag, className, text) {
    var n = document.createElement(tag);
    if (className) n.className = className;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }

  function notice(kind, title, detail) {
    var box = node("div", "notice " + kind);
    box.appendChild(node("h2", null, title));
    if (detail) box.appendChild(node("p", null, detail));
    return box;
  }

  function setStatus(state, text) {
    el.status.dataset.state = state;
    el.statusText.textContent = text;
  }

  // -------------------------------------------------------------- health
  function checkHealth() {
    var controller = new AbortController();
    var timer = setTimeout(function () {
      controller.abort();
    }, 20000);

    fetch(normaliseBase(configuredBase()) + "/health", {
      headers: headers(),
      signal: controller.signal,
    })
      .then(function (response) {
        // A 503 still carries a useful body: it means reachable but unhealthy.
        return response.json().catch(function () {
          return {};
        }).then(function (body) {
          clearTimeout(timer);
          if (body && body.status) {
            setStatus(body.status, body.status + " · v" + (body.version || "?"));
            if (body.database) el.status.title = body.database;
            return;
          }
          setStatus("degraded", "reachable · " + response.status);
        });
      })
      .catch(function () {
        clearTimeout(timer);
        setStatus("error", "API unreachable");
      });
  }

  // ------------------------------------------------------------ rendering
  function renderCitations(citations) {
    if (!citations || !citations.length) return null;
    var wrap = node("div", "citations");
    wrap.appendChild(node("h3", null, "Sources (" + citations.length + ")"));
    var list = document.createElement("ol");
    citations.forEach(function (c) {
      var item = document.createElement("li");

      var label = node("span", "src", c.title || c.source_uri || c.source_kind || "source");
      item.appendChild(label);
      if (label.textContent !== c.source_uri && c.source_uri) {
        item.appendChild(node("span", "sec", " " + c.source_uri));
      }
      if (c.section) item.appendChild(node("span", "sec", " § " + c.section));
      if (c.citation_id) {
        var marker = node("span", "sec", " [" + c.citation_id + "]");
        marker.style.fontFamily = "var(--mono)";
        item.appendChild(marker);
      }
      if (c.snippet) item.appendChild(node("div", "quote", c.snippet));
      list.appendChild(item);
    });
    wrap.appendChild(list);
    return wrap;
  }

  function renderAnswer(data) {
    var card = node("div", "card");

    var head = node("div", "answer-head");
    head.appendChild(
      node(
        "span",
        "badge " + (data.grounded ? "grounded" : "ungrounded"),
        data.refusal ? "refused" : data.grounded ? "grounded" : "not grounded"
      )
    );
    if (data.strategy) head.appendChild(node("span", null, "strategy: " + data.strategy));
    if (data.used_sql) head.appendChild(node("span", "badge sql", "sql"));
    if (typeof data.confidence === "number") {
      head.appendChild(node("span", null, "confidence " + data.confidence.toFixed(2)));
    }
    if (typeof data.latency_ms === "number") {
      head.appendChild(node("span", null, (data.latency_ms / 1000).toFixed(1) + "s"));
    }
    if (data.model) head.appendChild(node("span", null, data.model));
    if (data.trace_id) {
      var tid = node("span", null, "trace " + data.trace_id.slice(0, 8));
      tid.style.fontFamily = "var(--mono)";
      head.appendChild(tid);
    }
    card.appendChild(head);

    card.appendChild(node("div", "answer-body", data.answer || "(no answer)"));

    var citations = renderCitations(data.citations);
    if (citations) card.appendChild(citations);

    if (data.sql_statements && data.sql_statements.length) {
      var sqlBlock = node("details", "trace");
      sqlBlock.appendChild(node("summary", null, "SQL executed"));
      sqlBlock.appendChild(node("pre", null, data.sql_statements.join(";\n\n")));
      card.appendChild(sqlBlock);
    }

    if (data.debug) {
      var trace = node("details", "trace");
      trace.appendChild(node("summary", null, "Retrieval trace"));
      trace.appendChild(node("pre", null, JSON.stringify(data.debug, null, 2)));
      card.appendChild(trace);
    }

    return card;
  }

  function renderError(status, payload, headers) {
    var body = (payload && payload.detail) || "";
    if (status === 429) {
      var wait = headers && headers.get("Retry-After");
      var detail = body || "Too many requests.";
      if (wait) detail += " Try again in about " + wait + "s.";
      return notice("warn", "Rate limited", detail);
    }
    if (status === 503) {
      return notice(
        "error",
        "Backend unhealthy",
        "The API is up but its database is not reachable. If this is a free-tier host, " +
          "it may still be waking from sleep — try again in a minute."
      );
    }
    if (status === 401 || status === 403) {
      return notice("error", "Not authorised", body || "This endpoint requires an API key.");
    }
    return notice("error", "Request failed (" + status + ")", body);
  }

  // ----------------------------------------------------------------- ask
  function setBusy(busy, label) {
    el.button.disabled = busy;
    el.button.replaceChildren();
    if (busy) {
      el.button.appendChild(node("span", "spinner"));
      el.button.appendChild(document.createTextNode(" " + (label || "thinking")));
    } else {
      el.button.appendChild(document.createTextNode("Ask"));
    }
  }

  function submit(event) {
    event.preventDefault();
    var question = el.question.value.trim();
    if (!question) return;

    clear();
    setBusy(true);

    // Free-tier hosts sleep when idle and the first request can take a while.
    var waking = setTimeout(function () {
      setBusy(true, "waking the server…");
    }, WAKING_AFTER_MS);

    var controller = new AbortController();
    var timeout = setTimeout(function () {
      controller.abort();
    }, REQUEST_TIMEOUT_MS);

    fetch(normaliseBase(configuredBase()) + "/ask", {
      method: "POST",
      headers: headers(),
      body: JSON.stringify({
        question: question,
        include_debug: el.debugToggle.checked,
      }),
      signal: controller.signal,
    })
      .then(function (response) {
        return response.json().catch(function () {
          return {};
        }).then(function (payload) {
          clearTimeout(timeout);
          clearTimeout(waking);
          setBusy(false);
          if (response.ok) {
            el.answerArea.appendChild(renderAnswer(payload));
          } else {
            el.answerArea.appendChild(renderError(response.status, payload, response.headers));
          }
          checkHealth();
        });
      })
      .catch(function (err) {
        clearTimeout(timeout);
        clearTimeout(waking);
        setBusy(false);
        var aborted = err && err.name === "AbortError";
        el.answerArea.replaceChildren(
          notice(
            "error",
            aborted ? "Timed out" : "Cannot reach the API",
            aborted
              ? "No response within " + REQUEST_TIMEOUT_MS / 1000 +
                "s. A cold free-tier instance can take a while to start."
              : "Check the API base URL in Connection settings."
          )
        );
        setStatus("error", "API unreachable");
      });
  }

  // -------------------------------------------------------------- startup
  function renderExamples() {
    (CONFIG.examples || []).forEach(function (example) {
      var chip = node("button", "chip", example);
      chip.type = "button";
      chip.addEventListener("click", function () {
        el.question.value = example;
        el.question.focus();
      });
      el.examples.appendChild(chip);
    });
  }

  function loadSettingsUi() {
    el.apiBase.value = normaliseBase(configuredBase());
  }

  el.form.addEventListener("submit", submit);
  el.question.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
      el.form.requestSubmit();
    }
  });
  el.saveSettings.addEventListener("click", function () {
    window.localStorage.setItem(STORAGE_KEY, normaliseBase(el.apiBase.value));
    el.apiBase.value = normaliseBase(el.apiBase.value);
    checkHealth();
  });
  el.resetSettings.addEventListener("click", function () {
    window.localStorage.removeItem(STORAGE_KEY);
    window.localStorage.removeItem(API_KEY_STORAGE);
    loadSettingsUi();
    checkHealth();
  });

  renderExamples();
  loadSettingsUi();
  checkHealth();
  setInterval(checkHealth, HEALTH_INTERVAL_MS);
})();
