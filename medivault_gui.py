import customtkinter as ctk
import pyaudio
import numpy as np
from faster_whisper import WhisperModel
import queue
import threading
import time
import re
import requests

# --- Configuration ---
MODEL_SIZE = "base.en" 
SAMPLE_RATE = 16000
CHUNK_DURATION = 3  

KEYCLOAK_TOKEN_URL = "http://localhost:8080/realms/medivault-realm/protocol/openid-connect/token"
KEYCLOAK_CLIENT_ID = "medivault-client"
DOCTOR_USERNAME = "dr_santos"
DOCTOR_PASSWORD = "secure_password"
SPRING_BOOT_API_URL = "http://localhost:8081/api/ai/generate-soap"

# Set UI Theme
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class MediVaultApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Window Setup
        self.title("MediVault Ambient Clinical Assistant")
        self.geometry("700x500")
        
        # State Variables
        self.is_recording = False
        self.model = None
        self.audio_queue = queue.Queue()
        self.full_transcript = []
        
        # --- UI Elements ---
        # 1. Header
        self.header_label = ctk.CTkLabel(self, text="MediVault Dictation", font=("Roboto", 24, "bold"))
        self.header_label.pack(pady=15)

        # 2. Status Indicator
        self.status_label = ctk.CTkLabel(self, text="Status: Loading AI Model...", text_color="orange", font=("Roboto", 14))
        self.status_label.pack(pady=5)

        # 3. Main Text Box (Where the transcription appears)
        self.textbox = ctk.CTkTextbox(self, width=600, height=250, font=("Roboto", 16), wrap="word")
        self.textbox.pack(pady=10)
        self.textbox.insert("0.0", "Waiting to start...\n")
        self.textbox.configure(state="disabled") # Make it read-only for now

        # 4. Start/Stop Button
        self.record_btn = ctk.CTkButton(self, text="Start Consultation", command=self.toggle_recording, 
                                        fg_color="green", hover_color="darkgreen", height=50, font=("Roboto", 16, "bold"), state="disabled")
        self.record_btn.pack(pady=20)

        # Load the AI model in the background so the UI doesn't freeze on startup
        threading.Thread(target=self.init_ai_model, daemon=True).start()

    def init_ai_model(self):
        """Loads the Whisper model in the background."""
        self.model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8", cpu_threads=4)
        
        # FIXED: Use lambda to properly pass keyword arguments to customtkinter
        self.after(0, lambda: self.status_label.configure(text="Status: Ready", text_color="green"))
        self.after(0, lambda: self.record_btn.configure(state="normal"))

    def toggle_recording(self):
        """Handles the Start/Stop button clicks."""
        if not self.is_recording:
            # Start Recording
            self.is_recording = True
            self.full_transcript = []
            
            self.record_btn.configure(text="Stop & Transmit to EMR", fg_color="red", hover_color="darkred")
            self.status_label.configure(text="Status: Listening (Or say 'Stop')...", text_color="red")
            
            self.textbox.configure(state="normal")
            self.textbox.delete("0.0", "end")
            self.textbox.configure(state="disabled")

            # Start background threads
            threading.Thread(target=self.audio_capture_thread, daemon=True).start()
            threading.Thread(target=self.ai_transcription_thread, daemon=True).start()
        else:
            # Manual Stop via Button
            self.stop_and_transmit()

    def stop_and_transmit(self):
        """Stops hardware, compiles text, and triggers the network call."""
        if not self.is_recording: return
        
        self.is_recording = False
        self.record_btn.configure(text="Processing...", state="disabled", fg_color="gray")
        self.status_label.configure(text="Status: Compiling EMR Data...", text_color="orange")
        
        # Run network call in background to prevent UI freeze
        threading.Thread(target=self.process_payload, daemon=True).start()

    def append_to_ui_textbox(self, text):
        """Thread-safe way to write text to the GUI."""
        self.textbox.configure(state="normal")
        self.textbox.insert("end", text + " ")
        self.textbox.see("end") # Auto-scroll to bottom
        self.textbox.configure(state="disabled")

    # --- Background Threads ---

    def audio_capture_thread(self):
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=1024)
        chunk_size = int(SAMPLE_RATE * CHUNK_DURATION) * 2

        while self.is_recording:
            try:
                data = stream.read(chunk_size)
                self.audio_queue.put(data)
            except Exception as e:
                print(f"Audio error: {e}")
                break

        stream.stop_stream()
        stream.close()
        p.terminate()

    def ai_transcription_thread(self):
        while self.is_recording or not self.audio_queue.empty():
            if not self.audio_queue.empty():
                audio_bytes = self.audio_queue.get()
                audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                
                segments, info = self.model.transcribe(audio_np, beam_size=5, language="tl", vad_filter=True)
                
                for segment in segments:
                    text = segment.text.strip()
                    if text and len(text) > 2:
                        self.full_transcript.append(text)
                        
                        # Send text to GUI safely
                        self.after(0, self.append_to_ui_textbox, text)

                        if re.search(r'\bstop\b', text.lower()):
                            # Voice command triggered
                            self.after(0, self.stop_and_transmit)
                            return
            else:
                time.sleep(0.1)

    def process_payload(self):
        """Handles compiling the text and making the Spring Boot HTTP call."""
        final_text = " ".join(self.full_transcript)
        final_text = re.sub(r'(?i)\bstop\b[.,!?]*', '', final_text).strip()
        
        if final_text:
            # FIXED with lambda
            self.after(0, lambda: self.status_label.configure(text="Status: Transmitting to Spring Boot...", text_color="orange"))
            self.transmit_to_emr(final_text)
        else:
            # FIXED with lambda
            self.after(0, lambda: self.status_label.configure(text="Status: No audio detected.", text_color="gray"))
            self.after(0, self.reset_ui)

    def transmit_to_emr(self, final_text):
        """The Keycloak & Spring Boot integration block."""
        try:
            # 1. Get Token
            payload = {'client_id': KEYCLOAK_CLIENT_ID, 'grant_type': 'password', 'username': DOCTOR_USERNAME, 'password': DOCTOR_PASSWORD}
            token_res = requests.post(KEYCLOAK_TOKEN_URL, data=payload, timeout=5)
            token_res.raise_for_status()
            token = token_res.json().get('access_token')

            # 2. Post to Spring Boot
            headers = {'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'}
            api_res = requests.post(SPRING_BOOT_API_URL, json={'text': final_text}, headers=headers, timeout=10)
            api_res.raise_for_status()
            
            # FIXED: Success UI update
            self.after(0, lambda: self.status_label.configure(text="Status: Saved to EMR Successfully!", text_color="green"))
        except Exception as e:
            # FIXED: Failure UI update
            self.after(0, lambda: self.status_label.configure(text="Status: Network Error!", text_color="red"))
            print(f"Error: {e}")
        finally:
            self.after(2000, self.reset_ui)

    def reset_ui(self):
        self.record_btn.configure(text="Start Consultation", state="normal", fg_color="green", hover_color="darkgreen")

if __name__ == "__main__":
    app = MediVaultApp()
    app.mainloop()  