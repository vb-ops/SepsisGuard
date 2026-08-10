/* ============================================================================
   Voice commands — an alternative interaction channel alongside mouse/keyboard.
   ----------------------------------------------------------------------------
   Uses the Web Speech API (SpeechRecognition). This complements the existing
   text-to-speech readback: the dashboard could already speak, now it can listen.

   Loaded after client.js, so it reuses that file's element references, showToast()
   and logUsabilityEvent() rather than duplicating them.

   Safety: commands that place clinical orders or dismiss an alert deliberately do
   NOT act directly. They open the same confirmation dialog a click would, and need
   a spoken "confirm". Voice never places an order on its own.
   ========================================================================== */

const voiceListenBtn = document.getElementById("voice-listen-btn");
const voiceIcon = document.getElementById("voice-icon");
const voiceStatusText = document.getElementById("voice-status-text");
const voiceInputControl = document.getElementById("voice-input-control");
const voiceHud = document.getElementById("voice-hud");
const voiceHudTranscript = document.getElementById("voice-hud-transcript");
const voiceHudClose = document.getElementById("voice-hud-close");
const voiceHelpModal = document.getElementById("voice-help-modal");
const voiceHelpClose = document.getElementById("voice-help-close");
const voiceHelpOk = document.getElementById("voice-help-ok");
const voiceCmdGrid = document.getElementById("voice-cmd-grid");

const SpeechRecognitionCtor = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition = null;
let voiceListening = false;

// Speech recognition returns numbers inconsistently: "a p 15", "a p one five" and
// "a p fifteen" are all plausible for the same patient. Single digits are collected
// positionally ("one five" -> 15); teens/tens are parsed as whole values so
// "fifteen" and "twenty three" also resolve.
const DIGIT_WORDS = {
    zero: "0", oh: "0", o: "0", one: "1", won: "1", two: "2", to: "2", too: "2",
    three: "3", four: "4", for: "4", five: "5", six: "6", seven: "7",
    eight: "8", ate: "8", nine: "9"
};

const TEEN_WORDS = {
    ten: 10, eleven: 11, twelve: 12, thirteen: 13, fourteen: 14, fifteen: 15,
    sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19
};

const TENS_WORDS = {
    twenty: 20, thirty: 30, forty: 40, fourty: 40, fifty: 50,
    sixty: 60, seventy: 70, eighty: 80, ninety: 90
};

function normaliseSpeech(text) {
    return String(text || "").toLowerCase().trim().replace(/[.,!?;:]/g, "");
}

// Turn "a p zero zero one five", "a p 15" or "a fifteen" into a set letter and a
// numeric patient index.
function extractPatientToken(phrase) {
    const words = phrase.split(/\s+/);
    let set = "";
    let digitRun = "";     // positional digits: "one five" -> "15"
    let wholeValue = null; // spoken whole numbers: "fifteen", "twenty three"
    let pendingTens = 0;

    function flushTens() {
        if (pendingTens) {
            wholeValue = (wholeValue || 0) + pendingTens;
            pendingTens = 0;
        }
    }

    for (const w of words) {
        if (!set && (w === "a" || w === "alpha" || w === "eh")) { set = "A"; continue; }
        if (!set && (w === "b" || w === "bravo" || w === "be" || w === "bee")) { set = "B"; continue; }
        if (w === "p" || w === "patient" || w === "pee") continue;

        if (/^\d+$/.test(w)) { flushTens(); digitRun += w; continue; }

        if (TENS_WORDS[w] !== undefined) { flushTens(); pendingTens = TENS_WORDS[w]; continue; }

        if (TEEN_WORDS[w] !== undefined) {
            flushTens();
            wholeValue = (wholeValue || 0) + TEEN_WORDS[w];
            continue;
        }

        if (DIGIT_WORDS[w] !== undefined) {
            // A digit directly after a tens word completes it ("twenty three").
            if (pendingTens) {
                wholeValue = (wholeValue || 0) + pendingTens + parseInt(DIGIT_WORDS[w], 10);
                pendingTens = 0;
            } else {
                digitRun += DIGIT_WORDS[w];
            }
            continue;
        }
    }
    flushTens();

    if (!set) return null;
    let value = null;
    if (digitRun) value = parseInt(digitRun, 10);
    else if (wholeValue !== null) value = wholeValue;
    if (value === null || Number.isNaN(value)) return null;

    return { set: set, value: value };
}

// Match a spoken patient reference against whatever is in the dropdown now.
function resolvePatientFromSpeech(phrase) {
    const token = extractPatientToken(phrase);
    if (!token) return null;
    const options = Array.from(patientSelect.options).map(o => o.value).filter(Boolean);
    // Compare numerically so "15" matches p00015 regardless of zero padding.
    for (const v of options) {
        if (!v.startsWith(token.set + "_")) continue;
        if (parseInt(v.replace(/^[AB]_p/, ""), 10) === token.value) return v;
    }
    return null;
}

function setVoiceStatus(text, active) {
    if (voiceStatusText) voiceStatusText.textContent = text;
    if (voiceInputControl) voiceInputControl.classList.toggle("listening", !!active);
    if (voiceIcon) voiceIcon.className = active ? "fa-solid fa-microphone" : "fa-solid fa-microphone-slash";
    if (voiceListenBtn) voiceListenBtn.setAttribute("aria-pressed", active ? "true" : "false");
    if (voiceHud) voiceHud.classList.toggle("hidden", !active);
}

// Checked in order, so specific phrases must precede general ones.
const VOICE_COMMANDS = [
    { say: "help", test: function (p) { return /^(help|commands|what can i say)$/.test(p); },
      run: function () { return openVoiceHelp(); } },

    { say: "select patient A 15", test: function (p) { return /(patient|select|open|show)/.test(p) && !!extractPatientToken(p); },
      run: function (p) {
          const pid = resolvePatientFromSpeech(p);
          if (!pid) return "No matching patient in the current list";
          patientSelect.value = pid;
          patientSelect.dispatchEvent(new Event("change"));
          return "Selected " + pid;
      } },

    { say: "start replay", test: function (p) { return /^(start|play|begin)( replay| playback)?$/.test(p); },
      run: function () { if (playBtn.disabled) return "Select a patient first"; playBtn.click(); return "Replay started"; } },
    { say: "pause", test: function (p) { return /^(pause|halt)( replay| playback)?$/.test(p); },
      run: function () { if (pauseBtn.classList.contains("hidden")) return "Replay is not running"; pauseBtn.click(); return "Replay paused"; } },
    { say: "reset", test: function (p) { return /^reset( replay| playback)?$/.test(p); },
      run: function () { if (resetBtn.disabled) return "Nothing to reset"; resetBtn.click(); return "Replay reset"; } },

    { say: "next hour / previous hour", test: function (p) { return /^(next|previous|prev|back|forward)( hour| step)?$/.test(p); },
      run: function (p) {
          if (timelineSlider.disabled) return "Select a patient first";
          const fwd = /next|forward/.test(p);
          timelineSlider.value = fwd
              ? Math.min(+timelineSlider.max, +timelineSlider.value + 1)
              : Math.max(+timelineSlider.min, +timelineSlider.value - 1);
          timelineSlider.dispatchEvent(new Event("input"));
          return "Hour " + timelineSlider.value;
      } },
    { say: "go to hour 12", test: function (p) { return /^(go to |jump to )?hour \d+$/.test(p); },
      run: function (p) {
          if (timelineSlider.disabled) return "Select a patient first";
          const h = parseInt(p.match(/hour (\d+)/)[1], 10);
          timelineSlider.value = Math.max(+timelineSlider.min, Math.min(+timelineSlider.max, h));
          timelineSlider.dispatchEvent(new Event("input"));
          return "Hour " + timelineSlider.value;
      } },

    { say: "consult advisor", test: function (p) { return /(consult|ask)( the)?( sepsis)?( ai)?( advisor| doctor)/.test(p); },
      run: function () { if (consultAdvisorBtn.disabled) return "Select a patient first"; consultAdvisorBtn.click(); return "Consulting advisor"; } },
    { say: "read aloud", test: function (p) { return /^(read( it)?( aloud| out)?|speak)$/.test(p); },
      run: function () { readAloudBtn.click(); return "Reading assessment"; } },

    // The four below open the confirmation dialog instead of acting directly.
    { say: "order blood cultures", test: function (p) { return /blood culture/.test(p); },
      run: function () { if (btnOrderCultures.disabled) return "Select a patient first"; btnOrderCultures.click(); return "Confirm blood cultures?"; } },
    { say: "start IV fluids", test: function (p) { return /(fluid|resuscitation)/.test(p); },
      run: function () { if (btnOrderFluids.disabled) return "Select a patient first"; btnOrderFluids.click(); return "Confirm IV fluids?"; } },
    { say: "order antibiotics", test: function (p) { return /(antibiotic|antimicrobial)/.test(p); },
      run: function () { if (btnOrderAntibiotics.disabled) return "Select a patient first"; btnOrderAntibiotics.click(); return "Confirm antibiotics?"; } },
    { say: "dismiss alert", test: function (p) { return /(dismiss|silence)( the)?( alert| alarm)?/.test(p); },
      run: function () { if (btnDismissAlert.disabled) return "Select a patient first"; btnDismissAlert.click(); return "Confirm dismissal?"; } },

    { say: "confirm", test: function (p) { return /^(confirm|yes|accept|proceed)$/.test(p); },
      run: function () {
          if (actionModal.classList.contains("hidden")) return "Nothing to confirm";
          const buttons = Array.from(document.querySelectorAll("#action-modal-footer button"));
          const btn = buttons.filter(function (b) { return !/cancel/i.test(b.textContent); })[0];
          if (!btn) return "Nothing to confirm";
          btn.click();
          return "Confirmed";
      } },
    { say: "cancel", test: function (p) { return /^(cancel|no|never mind|nevermind|abort|stop)$/.test(p); },
      run: function () {
          if (!actionModal.classList.contains("hidden")) { closeModal(actionModal); return "Cancelled"; }
          if (!voiceHelpModal.classList.contains("hidden")) { closeVoiceHelp(); return "Closed"; }
          if (!aboutModal.classList.contains("hidden")) { closeModal(aboutModal); return "Closed"; }
          return "Nothing to cancel";
      } },

    { say: "switch layout", test: function (p) { return /(switch|toggle|change)( the)?( layout| view| columns?)/.test(p); },
      run: function () { layoutToggleBtn.click(); return "Layout: " + currentLayout; } },
    { say: "study info", test: function (p) { return /(study info|show metrics|show study|open study)/.test(p); },
      run: function () { openAboutModal(); return "Study info open"; } },
    { say: "mute / unmute", test: function (p) { return /^(mute|unmute)( voice| readback)?$/.test(p); },
      run: function () { toggleMuteBtn.click(); return isMuted ? "Readback muted" : "Readback active"; } },
    { say: "stop listening", test: function (p) { return /^(stop listening|voice off|sleep)$/.test(p); },
      run: function () { stopVoiceListening(); return "Voice commands off"; } }
];

function handleVoiceTranscript(rawText) {
    const phrase = normaliseSpeech(rawText);
    if (voiceHudTranscript) voiceHudTranscript.textContent = "“" + rawText + "”";
    if (!phrase) return;

    for (const cmd of VOICE_COMMANDS) {
        let matched = false;
        try { matched = !!cmd.test(phrase); } catch (e) { matched = false; }
        if (!matched) continue;

        let feedback;
        try { feedback = cmd.run(phrase); } catch (e) { feedback = "Command failed"; }
        showToast(feedback || "Done", "info", 3000);
        logUsabilityEvent("voice_command", "voice", phrase + " -> " + (feedback || "ok"));
        return;
    }

    showToast("Not recognised: “" + rawText + "”. Say “help” for commands.", "warning", 4000);
    logUsabilityEvent("voice_command", "voice", "unrecognised: " + phrase);
}

function startVoiceListening() {
    if (!SpeechRecognitionCtor) {
        showToast("This browser has no speech recognition. Chrome or Edge is required.", "error", 6000);
        return;
    }
    if (voiceListening) return;

    recognition = new SpeechRecognitionCtor();
    recognition.lang = "en-US";
    recognition.continuous = true;
    recognition.interimResults = false;
    recognition.maxAlternatives = 3;

    recognition.onstart = function () { voiceListening = true; setVoiceStatus("Listening…", true); };

    recognition.onresult = function (event) {
        for (let i = event.resultIndex; i < event.results.length; i++) {
            if (event.results[i].isFinal) handleVoiceTranscript(event.results[i][0].transcript);
        }
    };

    recognition.onerror = function (event) {
        if (event.error === "not-allowed" || event.error === "service-not-allowed") {
            showToast("Microphone permission denied.", "error", 5000);
            stopVoiceListening();
        } else if (event.error !== "no-speech") {
            // "no-speech" is routine during a pause, so it is not surfaced.
            showToast("Voice error: " + event.error, "error", 4000);
        }
    };

    // Chrome ends a session periodically; restart while the user still wants it on.
    recognition.onend = function () {
        if (voiceListening) {
            try {
                recognition.start();
            } catch (e) {
                voiceListening = false;
                setVoiceStatus("Voice Cmds Off", false);
            }
        } else {
            setVoiceStatus("Voice Cmds Off", false);
        }
    };

    try {
        recognition.start();
        showToast("Voice commands on. Say “help” for the list.", "success", 3500);
    } catch (e) {
        showToast("Could not start voice recognition.", "error", 4000);
    }
}

function stopVoiceListening() {
    voiceListening = false;
    if (recognition) { try { recognition.stop(); } catch (e) {} }
    setVoiceStatus("Voice Cmds Off", false);
}

function toggleVoiceListening() {
    if (voiceListening) { stopVoiceListening(); } else { startVoiceListening(); }
}

function openVoiceHelp() {
    if (voiceCmdGrid && !voiceCmdGrid.childElementCount) {
        voiceCmdGrid.innerHTML = VOICE_COMMANDS.map(function (c) {
            return '<div class="voice-cmd-row"><span class="voice-cmd-phrase">“'
                + escapeHtml(c.say) + '”</span></div>';
        }).join("");
    }
    openModal(voiceHelpModal);
    return "Command list open";
}

function closeVoiceHelp() { closeModal(voiceHelpModal); }

if (voiceListenBtn) voiceListenBtn.addEventListener("click", toggleVoiceListening);
if (voiceHudClose) voiceHudClose.addEventListener("click", stopVoiceListening);
if (voiceHelpClose) voiceHelpClose.addEventListener("click", closeVoiceHelp);
if (voiceHelpOk) voiceHelpOk.addEventListener("click", closeVoiceHelp);
if (voiceHelpModal) {
    voiceHelpModal.addEventListener("mousedown", function (e) {
        if (e.target === voiceHelpModal) closeVoiceHelp();
    });
}

// "V" toggles listening; Escape also closes the voice help dialog.
document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && voiceHelpModal && !voiceHelpModal.classList.contains("hidden")) {
        closeVoiceHelp();
        return;
    }
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea" || e.target.isContentEditable) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "v" || e.key === "V") toggleVoiceListening();
});

// Hide the control where the API is unavailable rather than offering a dead button.
if (!SpeechRecognitionCtor && voiceInputControl) {
    voiceInputControl.classList.add("hidden");
}
