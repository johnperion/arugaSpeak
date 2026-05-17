import pyaudio
import numpy as np
from faster_whisper import WhisperModel
import queue
import threading
import time
import re
import requests  # Added for HTTP communication

# --- AI Configuration ---
MODEL_SIZE = "small" 
SAMPLE_RATE = 16000
CHUNK_DURATION = 5  

# --- Enterprise Integration Configuration ---
# Update these to match your exact Keycloak and Spring Boot setup
KEYCLOAK_TOKEN_URL = "http://localhost:8080/realms/medivault-realm/protocol/openid-connect/token"
KEYCLOAK_CLIENT_ID = "medivault-client"  # The client name you created in Keycloak
DOCTOR_USERNAME = "dr_santos"            # Example doctor account in Keycloak
DOCTOR_PASSWORD = "secure_password"

SPRING_BOOT_API_URL = "http://localhost:8081/api/ai/generate-soap"

class AmbientClinicalAssistant:
    def __init__(self):
        print("Loading local AI model... (This stays 100% offline)")
        self.model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8", cpu_threads=4)
        
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.full_transcript = [] 

    def get_secure_token(self):
        """Authenticates with Keycloak to retrieve an active JWT."""
        print("\n[Security] Authenticating doctor with Keycloak IAM...")
        payload = {
            'client_id': KEYCLOAK_CLIENT_ID,
            'grant_type': 'password',
            'username': DOCTOR_USERNAME,
            'password': DOCTOR_PASSWORD
        }
        
        try:
            response = requests.post(KEYCLOAK_TOKEN_URL, data=payload, timeout=5)
            response.raise_for_status() # Throws an error if we get a 401/403
            
            # Extract the actual JWT string from the JSON response
            token = response.json().get('access_token')
            print("[Security] Authentication successful. Token acquired.")
            return token
            
        except requests.exceptions.RequestException as e:
            print(f"[Security Error] Failed to connect to Keycloak: {e}")
            print("Make sure your Docker container is running and credentials are correct.")
            return None

    def transmit_to_emr(self, final_text):
        """Secures the payload and POSTs it to the Spring Boot Middleware."""
        token = self.get_secure_token()
        
        if not token:
            print("Transmission aborted due to authentication failure.")
            return

        print("[Network] Transmitting encrypted payload to Spring Boot Middleware...")
        
        # Attach the JWT to the Authorization header
        headers = {
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json'
        }
        
        # The JSON payload structure expected by your Java @RestController
        payload = {
            'text': final_text
        }
        
        try:
            response = requests.post(SPRING_BOOT_API_URL, json=payload, headers=headers, timeout=10)
            response.raise_for_status()
            
            print("\n✅ SUCCESS: Data securely received by MediVault!")
            print("Spring Boot Response:", response.json())
            
        except requests.exceptions.RequestException as e:
            print(f"❌ [Network Error] Failed to reach Spring Boot Backend: {e}")
            print("Make sure your Java application is running on port 8081.")

    def record_audio(self):
        """Hardware thread: Captures audio from the microphone."""
        p = pyaudio.PyAudio()
        stream = p.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=1024)
        
        print("\n===================================================")
        print("🎙️ Ambient Clinical Assistant Active")
        print("🛑 Say 'STOP' to finalize and transmit to EMR.")
        print("===================================================\n")
        
        chunk_size = int(SAMPLE_RATE * CHUNK_DURATION) * 2

        while self.is_recording:
            try:
                data = stream.read(chunk_size)
                self.audio_queue.put(data)
            except Exception as e:
                print(f"Audio capture error: {e}")
                break

        stream.stop_stream()
        stream.close()
        p.terminate()

    def transcribe_audio(self):
        """AI thread: Transcribes audio and checks for the Stop command."""
        while self.is_recording or not self.audio_queue.empty():
            if not self.audio_queue.empty():
                audio_bytes = self.audio_queue.get()
                audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                
                segments, info = self.model.transcribe(audio_np, beam_size=5, language="tl", vad_filter=True)
                
                for segment in segments:
                    text = segment.text.strip()
                    if text and len(text) > 2:
                        self.full_transcript.append(text)
                        print(f"[Processing...]")

                        if re.search(r'\bstop\b', text.lower()):
                            print("\n[AI] Stop command detected. Finalizing...")
                            self.is_recording = False
                            break
            else:
                time.sleep(0.1) 
                
        self.print_final_transcript()

    def print_final_transcript(self):
        """Compiles text, cleans it, and initiates the API transmission."""
        final_text = " ".join(self.full_transcript)
        final_text = re.sub(r'(?i)\bstop\b[.,!?]*', '', final_text).strip()
        
        print("\n===================================================")
        print("📝 FINAL TRANSCRIPT:")
        print(final_text)
        print("===================================================")
        
        # Initiate the network transmission to the Java backend
        if final_text:
            self.transmit_to_emr(final_text)
        else:
            print("No audio detected. Transmission cancelled.")

    def start(self):
        self.is_recording = True
        record_thread = threading.Thread(target=self.record_audio)
        record_thread.start()
        
        try:
            self.transcribe_audio()
        except KeyboardInterrupt:
            self.is_recording = False
            
        record_thread.join()
        print("\nSession closed securely.")

if __name__ == "__main__":
    assistant = AmbientClinicalAssistant()
    assistant.start()