from pathlib import Path
import torch
import torchaudio
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import WhisperProcessor, WhisperForConditionalGeneration

class WhisperASR:
    def __init__(self,
                 audio_dir : str,
                 model_name: str="openai/whisper-large-v3",
                 language="ja",  
                 max_workers=4):
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name)
        self.model.eval()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.language = language
        self.max_workers = max_workers
        self. audio_dir = audio_dir

    def _transcribe(self, path):
        try:
            waveform, sr = torchaudio.load(path)
            if sr != 16000:
                waveform = torchaudio.functional.resample(waveform, sr, 16000)

            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)

            inputs = self.processor(waveform.squeeze(), sampling_rate=16000, return_tensors="pt")
            input_features = inputs["input_features"].to(self.device)

            forced_decoder_ids = self.processor.get_decoder_prompt_ids(language=self.language, task="transcribe")

            with torch.no_grad():
                predicted_ids = self.model.generate(input_features, attention_mask=input_features.ne(self.model.config.pad_token_id), forced_decoder_ids=forced_decoder_ids)
            text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            print(f"[OK] {path}")
            return {"text": text}
        except Exception as e:
            print(f"[ERROR] {path}: {str(e)}")
            return {"text": ""}
        
    def _get_sorted_audio_paths(self):
        paths = [str(x) for x in Path(self.audio_dir).glob("*.wav")]
        paths = sorted(paths, key=lambda x: int(x.split('.')[0].split("_")[-1]))
        return paths

    def _transcribe_batch(self, audio_paths):
        results = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._transcribe, path): path for path in audio_paths}
            for future in as_completed(futures):
                path = futures[future]
                results[path] = future.result()
                
        return [results[path] for path in audio_paths]
    
    def generate(self):
        audio_paths = self._get_sorted_audio_paths()
        asr_results = self._transcribe_batch(audio_paths)
        return asr_results


class SenseVoiceASR:
    def __init__(self,
                 audio_dir : str,
                 model_name: str="iic/SenseVoiceSmall",
                 language="ja",  
                 max_workers=4):
        pass


if __name__ == "__main__":
    
    asr = WhisperASR(audio_dir="/home/muyun/VScode/project/ASR/data/audio_segment", 
                     model_name="openai/whisper-large-v3", 
                     language="ja", 
                     max_workers=10)

    results = asr._transcribe('/home/muyun/VScode/project/ASR/data/audio_segments/evatioin_trip1_27.wav')

    print(results)
