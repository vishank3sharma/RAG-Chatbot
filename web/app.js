"use strict";

(() => {
  const transcript = document.getElementById("transcript");
  const welcome = document.getElementById("welcome");
  const form = document.getElementById("composer");
  const input = document.getElementById("message");
  const send = document.getElementById("send");
  const chips = Array.from(document.querySelectorAll("[data-question]"));

  const FAILURE = "The assistant could not answer just now.";
  const REMOVED = "Personal data was removed.";
  let busy = false;

  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined) {
      node.textContent = text;
    }
    return node;
  }

  function scrollDown() {
    transcript.scrollTop = transcript.scrollHeight;
  }

  function resize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 160) + "px";
  }

  function setBusy(value) {
    busy = value;
    send.disabled = value;
    for (const chip of chips) {
      chip.disabled = value;
    }
  }

  function addUserTurn(text) {
    const turn = make("div", "turn user", text);
    transcript.append(turn);
    scrollDown();
    return turn;
  }

  function addNotice(text) {
    transcript.append(make("p", "notice", text));
    scrollDown();
  }

  function addAssistantTurn(body) {
    const turn = make("div", "turn assistant");
    turn.append(make("p", "answer", body.answer || ""));

    if (body.citation && body.citation.url) {
      const source = make("p", "source");
      source.append(document.createTextNode("Source: "));
      const link = make("a", "", body.citation.title || body.citation.url);
      link.href = body.citation.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      source.append(link);
      turn.append(source);
    }

    if (body.last_updated) {
      turn.append(make("p", "updated", `Last updated from sources: ${body.last_updated}`));
    }

    const path = body.path || {};
    const chunkIds = Array.isArray(path.chunk_ids) ? path.chunk_ids : [];
    if (chunkIds.length > 0) {
      const details = make("details", "path");
      details.append(make("summary", "", "Answer path"));

      const list = make("ul");
      list.append(make("li", "", `Pages indexed: ${path.pages_indexed}`));
      for (const chunkId of chunkIds) {
        list.append(make("li", "", `Chunk: ${chunkId}`));
      }
      if (path.cited_url) {
        list.append(make("li", "", `Cited URL: ${path.cited_url}`));
      }

      details.append(list);
      turn.append(details);
    }

    transcript.append(turn);
    scrollDown();
  }

  async function ask(raw) {
    const question = (raw || "").trim();
    if (!question || busy) {
      return;
    }

    if (welcome && welcome.isConnected) {
      welcome.remove();
    }

    const userTurn = addUserTurn(question);
    input.value = "";
    resize();
    setBusy(true);

    let answered = false;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: question }),
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      const body = await response.json();
      if (body.kind === "pii") {
        userTurn.textContent = REMOVED;
        userTurn.classList.add("removed");
      }
      addAssistantTurn(body);
      answered = true;
    } catch (error) {
      addNotice(FAILURE);
    } finally {
      setBusy(false);
      if (!answered) {
        input.value = question;
        resize();
        input.focus();
      }
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    ask(input.value);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  input.addEventListener("input", resize);

  for (const chip of chips) {
    chip.addEventListener("click", () => ask(chip.dataset.question));
  }

  resize();
  input.focus();
})();
