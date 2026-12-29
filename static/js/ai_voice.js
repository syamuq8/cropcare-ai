/**
 * CropCare AI — Integrated AI Agronomy & Telugu Voice Assistant + WhatsApp Helper
 * Uses native Web Speech API (SpeechRecognition + SpeechSynthesis) with zero heavy dependencies.
 */
(function () {
  "use strict";

  const i18n = window.CC_I18N || {};
  const fab = document.getElementById("ccAiFab");
  const drawer = document.getElementById("ccAiDrawer");
  const closeBtn = document.getElementById("ccAiCloseBtn");
  const messagesBox = document.getElementById("ccAiMessages");
  const queryInput = document.getElementById("ccAiInput");
  const sendBtn = document.getElementById("ccAiSendBtn");
  const micBtn = document.getElementById("ccAiMicBtn");
  const stopVoiceBtn = document.getElementById("ccAiStopVoiceBtn");
  const voiceStatusEl = document.getElementById("ccAiVoiceStatus");
  const langSelect = document.getElementById("ccAiLangSelect");

  let activeRecognition = null;
  let lastVoiceText = "";

  function getSelectedVoiceLang() {
    if (langSelect && langSelect.value) {
      return langSelect.value;
    }
    return i18n.lang === "hi" ? "hi" : i18n.lang === "en" ? "en" : "te";
  }

  function toSpeechLocale(langCode) {
    if (langCode === "te") return "te-IN";
    if (langCode === "hi") return "hi-IN";
    return "en-IN";
  }

  function openDrawer() {
    if (!drawer) return;
    drawer.classList.add("is-open");
    drawer.setAttribute("aria-hidden", "false");
    if (queryInput) {
      setTimeout(() => queryInput.focus(), 120);
    }
  }

  function closeDrawer() {
    if (!drawer) return;
    drawer.classList.remove("is-open");
    drawer.setAttribute("aria-hidden", "true");
  }

  function stopSpeaking() {
    try {
      if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    } catch (_) {}
    if (stopVoiceBtn) stopVoiceBtn.classList.add("d-none");
    if (voiceStatusEl) voiceStatusEl.textContent = "";
  }

  function speakText(text, langCode) {
    if (!text) return;
    lastVoiceText = text;
    if (!("speechSynthesis" in window)) {
      if (voiceStatusEl) {
        voiceStatusEl.textContent = "Text reply ready (TTS unsupported on this device).";
      }
      return;
    }
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      const locale = toSpeechLocale(langCode || "te");
      utter.lang = locale;
      utter.rate = 0.96;
      const voices = window.speechSynthesis.getVoices ? window.speechSynthesis.getVoices() : [];
      const matched =
        voices.find((v) => v.lang && v.lang.toLowerCase() === locale.toLowerCase()) ||
        voices.find((v) => v.lang && v.lang.toLowerCase().startsWith((langCode || "te").toLowerCase()));
      if (matched) {
        utter.voice = matched;
      }
      utter.onstart = () => {
        if (stopVoiceBtn) stopVoiceBtn.classList.remove("d-none");
        if (voiceStatusEl) {
          voiceStatusEl.textContent = langCode === "te" ? "తెలుగు వాయిస్ వినిపిస్తోంది..." : "Speaking...";
        }
      };
      utter.onend = () => {
        if (stopVoiceBtn) stopVoiceBtn.classList.add("d-none");
        if (voiceStatusEl) voiceStatusEl.textContent = "";
      };
      utter.onerror = () => {
        if (stopVoiceBtn) stopVoiceBtn.classList.add("d-none");
      };
      window.speechSynthesis.speak(utter);
    } catch (_) {
      if (stopVoiceBtn) stopVoiceBtn.classList.add("d-none");
    }
  }

  function appendMessage(role, text, extra) {
    if (!messagesBox) return;
    const bubble = document.createElement("div");
    bubble.className = role === "user" ? "cc-ai-msg cc-ai-msg-user" : "cc-ai-msg cc-ai-msg-bot";

    const bodyEl = document.createElement("div");
    bodyEl.className = "cc-ai-msg-text";
    bodyEl.textContent = text || "";
    bubble.appendChild(bodyEl);

    if (role !== "user" && extra) {
      const actions = document.createElement("div");
      actions.className = "d-flex flex-wrap gap-1 mt-2";

      if (extra.voice_text || text) {
        const readBtn = document.createElement("button");
        readBtn.type = "button";
        readBtn.className = "btn btn-sm btn-outline-success py-0 px-2";
        readBtn.style.fontSize = "0.75rem";
        readBtn.innerHTML = '<i class="bi bi-volume-up me-1"></i>వినండి / Listen';
        readBtn.addEventListener("click", () => {
          speakText(extra.voice_text || text, extra.detected_lang || getSelectedVoiceLang());
        });
        actions.appendChild(readBtn);
      }

      if (extra.whatsapp_order_url) {
        const waLink = document.createElement("a");
        waLink.href = extra.whatsapp_order_url;
        waLink.target = "_blank";
        waLink.rel = "noopener noreferrer";
        waLink.className = "btn btn-sm btn-whatsapp py-0 px-2";
        waLink.style.fontSize = "0.75rem";
        waLink.innerHTML = '<i class="bi bi-whatsapp me-1"></i>Shop WhatsApp';
        actions.appendChild(waLink);
      }

      if (actions.children.length > 0) {
        bubble.appendChild(actions);
      }
    }

    messagesBox.appendChild(bubble);
    messagesBox.scrollTop = messagesBox.scrollHeight;
  }

  function detectActiveAnalysisId() {
    const attrEl = document.querySelector("[data-cc-analysis-id]");
    if (attrEl) {
      const val = parseInt(attrEl.getAttribute("data-cc-analysis-id"), 10);
      if (!Number.isNaN(val)) return val;
    }
    return null;
  }

  async function askAssistant(queryText, overrideLang, overrideAnalysisId, autoSpeak) {
    const q = (queryText || "").trim();
    if (!q) return;
    const lang = overrideLang || getSelectedVoiceLang();
    const analysisId = overrideAnalysisId || detectActiveAnalysisId();

    appendMessage("user", q);
    if (queryInput) queryInput.value = "";
    if (voiceStatusEl) {
      voiceStatusEl.textContent = i18n.voiceThinking || "AI analyzing...";
    }

    try {
      const resp = await fetch("/api/ai-assistant", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          lang: lang,
          analysis_id: analysisId,
        }),
      });
      if (!resp.ok) throw new Error("API error");
      const data = await resp.json();
      appendMessage("bot", data.reply, data);
      if (voiceStatusEl) voiceStatusEl.textContent = "";
      if (autoSpeak !== false) {
        speakText(data.voice_text || data.reply, data.detected_lang || lang);
      }
    } catch (_) {
      if (voiceStatusEl) voiceStatusEl.textContent = "";
      appendMessage("bot", "క్షమించండి, AI సేవలో తాత్కాలిక లోపం ఉంది. దయచేసి మళ్ళీ ప్రయత్నించండి.");
    }
  }

  async function listenReport(analysisId, reqLang) {
    const lang = reqLang || "te";
    openDrawer();
    if (langSelect) langSelect.value = lang;
    if (voiceStatusEl) {
      voiceStatusEl.textContent = i18n.voiceThinking || "Preparing Telugu audio report...";
    }
    try {
      const resp = await fetch(`/api/voice-summary/${analysisId}?lang=${encodeURIComponent(lang)}`);
      if (!resp.ok) throw new Error("Summary error");
      const data = await resp.json();
      appendMessage("bot", data.voice_text, {
        voice_text: data.voice_text,
        detected_lang: data.lang || lang,
        whatsapp_order_url: data.whatsapp_order_url,
      });
      if (voiceStatusEl) voiceStatusEl.textContent = "";
      speakText(data.voice_text, data.lang || lang);
    } catch (_) {
      if (voiceStatusEl) voiceStatusEl.textContent = "";
      appendMessage("bot", "Unable to load audio summary right now.");
    }
  }

  function startSpeechRecognition() {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      if (voiceStatusEl) {
        voiceStatusEl.textContent = i18n.voiceNotSupported || "Speech input unsupported in this browser.";
      }
      return;
    }

    if (activeRecognition) {
      try {
        activeRecognition.stop();
      } catch (_) {}
      activeRecognition = null;
      return;
    }

    const lang = getSelectedVoiceLang();
    const rec = new SpeechRec();
    rec.lang = toSpeechLocale(lang);
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    activeRecognition = rec;

    if (micBtn) micBtn.classList.add("is-listening");
    if (voiceStatusEl) {
      voiceStatusEl.textContent = i18n.voiceListening || "Listening... Speak in Telugu / English";
    }

    rec.onresult = (event) => {
      const transcript =
        event.results && event.results[0] && event.results[0][0]
          ? event.results[0][0].transcript
          : "";
      if (transcript) {
        if (queryInput) queryInput.value = transcript;
        askAssistant(transcript, lang, null, true);
      }
    };

    rec.onerror = () => {
      if (voiceStatusEl) {
        voiceStatusEl.textContent =
          lang === "te"
            ? "మైక్ స్పష్టంగా వినపడలేదు — దయచేసి మళ్ళీ ప్రయత్నించండి లేదా టైప్ చేయండి."
            : "Could not hear clearly — please try again or type your question.";
      }
    };

    rec.onend = () => {
      activeRecognition = null;
      if (micBtn) micBtn.classList.remove("is-listening");
    };

    try {
      rec.start();
    } catch (_) {
      activeRecognition = null;
      if (micBtn) micBtn.classList.remove("is-listening");
    }
  }

  if (fab) fab.addEventListener("click", openDrawer);
  if (closeBtn) closeBtn.addEventListener("click", closeDrawer);
  if (stopVoiceBtn) stopVoiceBtn.addEventListener("click", stopSpeaking);
  if (micBtn) micBtn.addEventListener("click", startSpeechRecognition);

  if (sendBtn && queryInput) {
    sendBtn.addEventListener("click", () => askAssistant(queryInput.value));
    queryInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        askAssistant(queryInput.value);
      }
    });
  }

  document.addEventListener("click", (e) => {
    const quickBtn = e.target.closest("[data-cc-ai-prompt]");
    if (quickBtn) {
      const prompt = quickBtn.getAttribute("data-cc-ai-prompt");
      const lang = quickBtn.getAttribute("data-cc-ai-lang") || getSelectedVoiceLang();
      openDrawer();
      if (langSelect && lang) langSelect.value = lang;
      askAssistant(prompt, lang, null, true);
      return;
    }

    const listenBtn = e.target.closest("[data-cc-listen-report]");
    if (listenBtn) {
      const aid = parseInt(listenBtn.getAttribute("data-cc-listen-report"), 10);
      const lang = listenBtn.getAttribute("data-cc-voice-lang") || "te";
      if (!Number.isNaN(aid)) {
        listenReport(aid, lang);
      }
      return;
    }

    const openAiBtn = e.target.closest(".cc-open-ai-voice");
    if (openAiBtn) {
      const lang = openAiBtn.getAttribute("data-cc-voice-lang");
      if (lang && langSelect) langSelect.value = lang;
      openDrawer();
    }
  });

  // Load voices proactively if browser supports speechSynthesis
  if ("speechSynthesis" in window && typeof window.speechSynthesis.onvoiceschanged !== "undefined") {
    window.speechSynthesis.onvoiceschanged = () => {
      window.speechSynthesis.getVoices();
    };
  }

  window.CropCareVoice = {
    open: openDrawer,
    close: closeDrawer,
    speak: speakText,
    stop: stopSpeaking,
    listenReport,
    ask: askAssistant,
    getLastVoiceText: () => lastVoiceText,
  };
})();
