import pyaudio
import numpy as np
from faster_whisper import WhisperModel
import queue
import threading
import time

# --- Configuration ---
# 'base.en' is lightweight and fast. For production medical use, 
# you might use 'small.en' or 'medium' depending on the hospital PC's RAM.
# MODEL_SIZE = "base.en" 
MODEL_SIZE = "small" 
SAMPLE_RATE = 16000
CHUNK_DURATION = 6  # Transcribe every 3 seconds of audio

class AmbientClinicalAssistant:
    def __init__(self):
        print("Loading local AI model... (This stays 100% offline)")
        # Using int8 quantization allows this to run very fast on standard hospital workstation CPUs
        self.model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8", cpu_threads=4)
        
        self.audio_queue = queue.Queue()
        self.is_recording = False

    def record_audio(self):
        """Hardware thread: Captures audio from the microphone and queues it."""
        p = pyaudio.PyAudio()
        
        # Whisper requires 16kHz Mono audio
        stream = p.open(format=pyaudio.paInt16,
                        channels=1,
                        rate=SAMPLE_RATE,
                        input=True,
                        frames_per_buffer=1024)
        
        print("\nMicrophone active. Start dictating... (Press Ctrl+C to stop)")
        
        # Calculate how many bytes make up our CHUNK_DURATION
        chunk_size = int(SAMPLE_RATE * CHUNK_DURATION) * 2 # *2 because int16 is 2 bytes

        while self.is_recording:
            try:
                # Read a block of audio
                data = stream.read(chunk_size)
                self.audio_queue.put(data)
            except Exception as e:
                print(f"Audio capture error: {e}")
                break

        stream.stop_stream()
        stream.close()
        p.terminate()

    def transcribe_audio(self):
        """AI thread: Pulls audio from the queue and runs the Whisper model."""
        while self.is_recording or not self.audio_queue.empty():
            if not self.audio_queue.empty():
                audio_bytes = self.audio_queue.get()
                
                # Convert raw int16 bytes to the float32 array that Whisper expects
                audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                
                # Run the transcription
                # segments, info = self.model.transcribe(audio_np, beam_size=5)
                segments, info = self.model.transcribe(audio_np, beam_size=5, language="tl", vad_filter=True)
                
                for segment in segments:
                    # Filter out empty or hallucinated background noise
                    if segment.text.strip() and len(segment.text) > 2:
                        print(f"Dr. Angel Sia: {segment.text.strip()}")
                        
                        # TODO: Here is where we will take `segment.text` and HTTP POST 
                        # it to your Spring Boot /api/ai/generate-soap endpoint.
            else:
                time.sleep(0.1) # Prevent CPU spinning when queue is empty

    def start(self):
        self.is_recording = True
        
        # Start the microphone hardware listener in a background thread
        record_thread = threading.Thread(target=self.record_audio)
        record_thread.start()
        
        # Start the AI transcription in the main thread
        try:
            self.transcribe_audio()
        except KeyboardInterrupt:
            print("\nStopping Clinical Assistant...")
            self.is_recording = False
            record_thread.join()
            print("Session closed securely.")

if __name__ == "__main__":
    assistant = AmbientClinicalAssistant()
    assistant.start()