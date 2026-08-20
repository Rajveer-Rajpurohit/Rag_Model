// DOM Elements
const actionBtn = document.getElementById('actionBtn');
const actionIcon = document.getElementById('actionIcon');
const appContainer = document.getElementById('appContainer');
const micStatus = document.getElementById('micStatus');
const latencyValue = document.getElementById('latencyValue');
const sourceModal = document.getElementById('sourceModal');
const modalContent = document.getElementById('modalContent');
const textInput = document.getElementById('textInput');
const messageDisplay = document.getElementById('messageDisplay');

let isRecording = false;
let audioStream = null;
let appStarted = false; // To track if we've shown the top sections

// New MediaRecorder variables
let mediaRecorder;
let audioChunks = [];
let audioContext;
let analyser;
let microphone;
let checkSilenceInterval;
let lastSoundTime;
const SILENCE_THRESHOLD = 5; // amplitude threshold (0-128)
const SILENCE_DURATION = 4500; // 4.5 seconds

// States: IDLE, RECORDING, READY_TO_SEND, TRANSCRIBING
let currentState = 'IDLE';

function updateButtonUI() {
    actionBtn.classList.remove('active-mic');
    if (currentState === 'IDLE') {
        actionIcon.className = 'ph ph-microphone';
        textInput.placeholder = "Type a message or click the mic to speak...";
        textInput.disabled = false;
    } else if (currentState === 'RECORDING') {
        actionIcon.className = 'ph ph-stop-circle'; // Stop icon while recording
        actionBtn.classList.add('active-mic');
        textInput.placeholder = "Listening... Click to finish.";
        textInput.disabled = true; // disable typing while recording
    } else if (currentState === 'TRANSCRIBING') {
        actionIcon.className = 'ph ph-spinner ph-spin'; // Spinner while transcribing
        textInput.disabled = true;
    } else if (currentState === 'READY_TO_SEND') {
        actionIcon.className = 'ph ph-paper-plane-right'; // Send icon
        textInput.placeholder = "Ready to send...";
        textInput.disabled = false;
    }
}

// Typing listener to change mic to send
textInput.addEventListener('input', () => {
    if (textInput.value.trim() !== '') {
        currentState = 'READY_TO_SEND';
    } else if (!isRecording) {
        currentState = 'IDLE';
    }
    updateButtonUI();
});

// Action Button Logic
actionBtn.addEventListener('click', async () => {
    if (currentState === 'IDLE') {
        // 1. Start recording
        try {
            audioStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            
            // --- Silence Detection Setup ---
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
            analyser = audioContext.createAnalyser();
            analyser.fftSize = 512;
            microphone = audioContext.createMediaStreamSource(audioStream);
            microphone.connect(analyser);

            const bufferLength = analyser.frequencyBinCount;
            const dataArray = new Uint8Array(bufferLength);
            lastSoundTime = Date.now();

            checkSilenceInterval = setInterval(() => {
                if (currentState !== 'RECORDING') return;

                analyser.getByteTimeDomainData(dataArray);
                let isSilent = true;
                for (let i = 0; i < bufferLength; i++) {
                    const amplitude = Math.abs(dataArray[i] - 128); // 128 is zero-point
                    if (amplitude > SILENCE_THRESHOLD) {
                        isSilent = false;
                        break;
                    }
                }

                if (!isSilent) {
                    lastSoundTime = Date.now();
                } else {
                    if (Date.now() - lastSoundTime > SILENCE_DURATION) {
                        // Auto-stop after silence
                        clearInterval(checkSilenceInterval);
                        if (audioContext && audioContext.state !== 'closed') audioContext.close();
                        if (mediaRecorder && mediaRecorder.state === "recording") {
                            mediaRecorder.stop();
                            audioStream.getTracks().forEach(track => track.stop());
                        }
                        isRecording = false;
                    }
                }
            }, 100);
            // --- End Silence Detection Setup ---

            mediaRecorder = new MediaRecorder(audioStream);
            audioChunks = [];

            mediaRecorder.ondataavailable = (event) => {
                audioChunks.push(event.data);
            };

            mediaRecorder.onstop = async () => {
                clearInterval(checkSilenceInterval);
                if (audioContext && audioContext.state !== 'closed') {
                    audioContext.close().catch(console.error);
                }

                const audioBlob = new Blob(audioChunks, { type: "audio/webm" });
                const formData = new FormData();
                formData.append("audio", audioBlob, "recording.webm");

                textInput.value = "Transcribing...";
                currentState = 'TRANSCRIBING';
                updateButtonUI();

                try {
                    const response = await fetch("http://127.0.0.1:8000/voice", {
                        method: "POST",
                        body: formData
                    });
                    
                    const data = await response.json();
                    textInput.value = data.transcript;
                    
                    currentState = 'READY_TO_SEND';
                    micStatus.textContent = 'Audio Transcribed';
                    micStatus.classList.remove('success');
                    updateButtonUI();
                } catch (e) {
                    console.error("Transcription failed:", e);
                    textInput.value = "";
                    textInput.placeholder = "Failed to transcribe. Try typing...";
                    currentState = 'IDLE';
                    updateButtonUI();
                }
            };

            mediaRecorder.start();
            isRecording = true;
            currentState = 'RECORDING';
            micStatus.textContent = 'Listening...';
            micStatus.classList.add('success');
            updateButtonUI();

        } catch (err) {
            console.error('Error accessing microphone:', err);
            micStatus.textContent = 'Access Denied';
            micStatus.classList.add('danger');
            alert('Please allow microphone permissions to use this feature.');
        }
    } else if (currentState === 'RECORDING') {
        // 2. Stop recording manually
        clearInterval(checkSilenceInterval);
        if (audioContext && audioContext.state !== 'closed') {
            audioContext.close().catch(console.error);
        }
        if (mediaRecorder && mediaRecorder.state === "recording") {
            mediaRecorder.stop();
            audioStream.getTracks().forEach(track => track.stop());
        }
        isRecording = false;
        // State updates are handled inside mediaRecorder.onstop
    } else if (currentState === 'READY_TO_SEND') {
        // 3. Send message
        
        // Show top sections if they are hidden
        if (!appStarted) {
            appContainer.classList.remove('initial-state');
            appStarted = true;
        }

        const msgText = textInput.value.trim() || "[Audio sent]";

        // Add user message to display visually
        const userMsgWrapper = document.createElement('div');
        userMsgWrapper.className = 'message-wrapper';
        userMsgWrapper.style.justifyContent = 'flex-end';
        userMsgWrapper.innerHTML = `
            <div class="message-bubble" style="background: var(--accent-color); border: none;">
                <p style="margin-bottom: 0;">${msgText}</p>
            </div>
        `;
        messageDisplay.appendChild(userMsgWrapper);

        // Reset state back to mic
        textInput.value = '';
        currentState = 'IDLE';
        micStatus.textContent = 'Inactive';
        updateButtonUI();
        
        // Scroll to bottom
        messageDisplay.scrollTop = messageDisplay.scrollHeight;

        // Simulate system reply
        setTimeout(() => {
            const sysMsgWrapper = document.createElement('div');
            sysMsgWrapper.className = 'message-wrapper backend-message';
            sysMsgWrapper.innerHTML = `
                <div class="message-bubble">
                    <p>I received your message: "${msgText}"</p>
                    <button class="source-btn" onclick="showSourceInfo(this)" data-source="Backend API v2.1, Latency: 45ms, Token usage: 12">
                        <i class="ph ph-info"></i> Source
                    </button>
                </div>
            `;
            messageDisplay.appendChild(sysMsgWrapper);
            messageDisplay.scrollTop = messageDisplay.scrollHeight;
        }, 1000);
    }
});

// Mock latency updater
setInterval(() => {
    if(appStarted) {
        const mockLatency = Math.floor(Math.random() * 20) + 30; // 30-50ms
        latencyValue.textContent = `${mockLatency} ms`;
    }
}, 3000);

// Modal Logic for Source Button
function showSourceInfo(buttonElement) {
    const sourceData = buttonElement.getAttribute('data-source');
    
    // Inject data into modal
    modalContent.innerHTML = `
        <div style="margin-bottom: 10px;"><strong>Source Info:</strong></div>
        <div style="background: rgba(0,0,0,0.5); padding: 15px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05); font-family: monospace;">
            ${sourceData}
        </div>
    `;
    
    // Show modal
    sourceModal.classList.add('show');
}

function closeModal() {
    sourceModal.classList.remove('show');
}

// Close modal when clicking outside of the modal content
window.addEventListener('click', (event) => {
    if (event.target === sourceModal) {
        closeModal();
    }
});
