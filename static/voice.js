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
// Set once we know why voice is unavailable, so the control can say so rather
// than inviting the user to retry something that cannot work.
let voiceUnavailableReason = null;

/* --- Engine selection -------------------------------------------------------
   Two recognition backends:

   "local"   Vosk running in this application's own server. Audio is streamed to
             localhost as PCM and never leaves the machine, so it works fully
             offline. Preferred whenever the model is installed.

   "browser" The Web Speech API. Convenient, but NOT on-device — Chrome streams
             audio to Google's servers, so it fails offline and sends anything
             spoken near the microphone off the machine. Fallback only.
--------------------------------------------------------------------------- */
let voiceEngine = null;          // "local" | "browser" | null
let voiceSocket = null;
let audioContext = null;
let audioStream = null;
let audioNode = null;
let audioSource = null;
const LOCAL_SAMPLE_RATE = 16000;

// Resolve which engine to use before the user first presses the button.
async function initVoiceEngine() {
    try {
        const res = await fetch("/api/voice_status");
        const status = await res.json();
        if (status.local_available) {
            voiceEngine = "local";
            if (voiceListenBtn) {
                voiceListenBtn.setAttribute(
                    "data-tooltip",
                    "Voice commands (V) — offline recognition, audio stays on this machine"
                );
            }
            return;
        }
        // No local model: fall back to the browser engine if it exists at all.
        voiceEngine = SpeechRecognitionCtor ? "browser" : null;
        if (voiceEngine === "browser" && voiceListenBtn) {
            voiceListenBtn.setAttribute(
                "data-tooltip",
                "Voice commands (V) — cloud recognition, needs internet. "
                + "Run scripts/fetch_voice_model.py for offline support."
            );
        }
    } catch (e) {
        voiceEngine = SpeechRecognitionCtor ? "browser" : null;
    }

    if (!voiceEngine && voiceInputControl) voiceInputControl.classList.add("hidden");
}

// Average-and-pick resampling from the AudioContext rate (usually 44.1/48 kHz)
// down to the 16 kHz mono the model expects, then float -> 16-bit PCM.
function downsampleToPcm16(input, inputRate, targetRate) {
    if (targetRate === inputRate) {
        const out = new Int16Array(input.length);
        for (let i = 0; i < input.length; i++) {
            const s = Math.max(-1, Math.min(1, input[i]));
            out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        return out;
    }

    const ratio = inputRate / targetRate;
    const outLength = Math.floor(input.length / ratio);
    const out = new Int16Array(outLength);
    let outIndex = 0;
    let inIndex = 0;

    while (outIndex < outLength) {
        const nextIn = Math.round((outIndex + 1) * ratio);
        let sum = 0;
        let count = 0;
        for (let i = inIndex; i < nextIn && i < input.length; i++) { sum += input[i]; count++; }
        const sample = count ? sum / count : 0;
        const clamped = Math.max(-1, Math.min(1, sample));
        out[outIndex] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
        outIndex++;
        inIndex = nextIn;
    }
    return out;
}

async function startLocalRecognition() {
    const wsScheme = window.location.protocol === "https:" ? "wss" : "ws";
    voiceSocket = new WebSocket(`${wsScheme}://${window.location.host}/ws/voice`);
    voiceSocket.binaryType = "arraybuffer";

    voiceSocket.onmessage = (event) => {
        let msg;
        try { msg = JSON.parse(event.data); } catch (e) { return; }

        if (msg.type === "transcript") {
            handleVoiceTranscript(msg.text);
        } else if (msg.type === "voice_unavailable") {
            showToast("Offline recognition unavailable: " + msg.reason, "error", 7000);
            stopVoiceListening();
        } else if (msg.type === "voice_ready") {
            showToast("Voice commands on (offline). Say “help” for the list.", "success", 3500);
        }
    };

    voiceSocket.onerror = () => {
        showToast("Could not reach the local speech service.", "error", 5000);
        stopVoiceListening();
    };

    try {
        audioStream = await navigator.mediaDevices.getUserMedia({
            audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
        });
    } catch (e) {
        showToast("Microphone permission denied.", "error", 5000);
        stopVoiceListening();
        return;
    }

    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    audioSource = audioContext.createMediaStreamSource(audioStream);

    // ScriptProcessorNode is deprecated but needs no extra module file, which keeps
    // the offline bundle self-contained. Buffer is 4096 frames (~85 ms at 48 kHz).
    audioNode = audioContext.createScriptProcessor(4096, 1, 1);
    audioNode.onaudioprocess = (e) => {
        if (!voiceSocket || voiceSocket.readyState !== WebSocket.OPEN) return;
        const pcm = downsampleToPcm16(
            e.inputBuffer.getChannelData(0), audioContext.sampleRate, LOCAL_SAMPLE_RATE
        );
        voiceSocket.send(pcm.buffer);
    };

    audioSource.connect(audioNode);
    // Chrome will not run a ScriptProcessor unless it reaches a destination; a muted
    // gain node satisfies that without echoing the microphone to the speakers.
    const mute = audioContext.createGain();
    mute.gain.value = 0;
    audioNode.connect(mute);
    mute.connect(audioContext.destination);

    voiceListening = true;
    setVoiceStatus("Listening… (offline)", true);
}

function stopLocalRecognition() {
    if (audioNode) { try { audioNode.disconnect(); audioNode.onaudioprocess = null; } catch (e) {} audioNode = null; }
    if (audioSource) { try { audioSource.disconnect(); } catch (e) {} audioSource = null; }
    if (audioStream) { audioStream.getTracks().forEach(t => t.stop()); audioStream = null; }
    if (audioContext) { try { audioContext.close(); } catch (e) {} audioContext = null; }
    if (voiceSocket) { try { voiceSocket.close(); } catch (e) {} voiceSocket = null; }
}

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
    if (voiceListening) return;

    // Prefer the local engine: it works offline and keeps audio on this machine.
    if (voiceEngine === "local") {
        startLocalRecognition();
        return;
    }

    if (!SpeechRecognitionCtor) {
        showToast("This browser has no speech recognition. Chrome or Edge is required.", "error", 6000);
        return;
    }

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
        switch (event.error) {
            case "no-speech":
                // Routine during a pause — not surfaced, keep listening.
                return;

            case "not-allowed":
            case "service-not-allowed":
                showToast("Microphone permission denied. Allow mic access to use voice commands.", "error", 6000);
                stopVoiceListening();
                return;

            case "audio-capture":
                showToast("No microphone found. Check that one is connected and enabled.", "error", 6000);
                stopVoiceListening();
                return;

            case "network":
                // The browser's SpeechRecognition is NOT on-device: Chrome streams
                // audio to Google's servers. With no internet (or the endpoint
                // blocked) it fails here. Stop rather than let onend retry forever.
                voiceUnavailableReason = "offline";
                showToast(
                    "Voice commands need an internet connection — the browser's speech "
                    + "recognition runs in the cloud, not on this machine. Keyboard shortcuts "
                    + "still work offline (press ? for the list).",
                    "warning", 9000
                );
                stopVoiceListening();
                return;

            case "aborted":
                return;

            default:
                showToast("Voice error: " + event.error, "error", 4000);
                stopVoiceListening();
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
    stopLocalRecognition();
    if (recognition) { try { recognition.stop(); } catch (e) {} }
    setVoiceStatus(voiceUnavailableReason === "offline" ? "Voice Needs Internet" : "Voice Cmds Off", false);
    if (voiceUnavailableReason === "offline" && voiceInputControl) {
        voiceInputControl.classList.add("unavailable");
        if (voiceListenBtn) {
            voiceListenBtn.setAttribute(
                "data-tooltip",
                "Unavailable offline — browser speech recognition is cloud-based"
            );
        }
    }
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

// Decide which engine to use as soon as the page is ready.
initVoiceEngine();
