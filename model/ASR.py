import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor,  pipeline
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List
from pathlib import Path
import json
import re
from tqdm import tqdm

class WhisperASR:
    def __init__(self,
                 audio_dir : str,
                 model_name: str = "openai/whisper-large-v3", 
                 device: str = "cuda:0", 
                 batch_size: int = 4):
        self.audio_dir = audio_dir
        self.device = device or torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model,
                tokenizer=self.processor.tokenizer,
                feature_extractor=self.processor.feature_extractor,
                generate_kwargs={"language":"japanese"},
                device=self.device
            )
        
        self.batch_size = batch_size

    def _asr_single(self, path) -> str:
        try:
            result = self.pipe(path, generate_kwargs={"language":"japanese"})
            print(f"[OK] {path}")
            return result
        except Exception as e:
            print(f"[ERROR] {path}: {str(e)}")
            return {"text": ""}

    def _batch_asr(self, paths: List[str]):
        # result_dict = {}
        # with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
        #     futures = {
        #         executor.submit(self._asr_single, path): path
        #         for path in paths
        #     }
        #     for future in as_completed(futures):
        #         path = futures[future]
        #         result_dict[path] = future.result()
        # # return result lists in file name(time) order
        # return [result_dict[path] for path in paths]
        results = []
        
        def chunk(lst, n):
            for i in range(0, len(lst), n):
                yield lst[i:i + n]

        for batch_paths in tqdm(chunk(paths, self.batch_size), unit="batch"):
            result = self.pipe(input_features=batch_paths, generate_kwargs={"language":"japanese"})
            results.extend(result)
            
        return results

    def _get_sorted_audio_paths(self):
        paths = [str(x) for x in Path(self.audio_dir).glob("*.wav")]
        paths = sorted(paths, key=lambda x: int(x.split('.')[0].split("_")[-1]))
        return paths

    def generate(self):
        audio_paths = self._get_sorted_audio_paths()
        asr_results = self._batch_asr(audio_paths)
        return asr_results

    def dump(self, output_dir : str=None):
        if output_dir is None:
            p = Path(self.audio_dir)
            p.joinpath("transcript").mkdir(exist_ok=True)
            output_dir = p.joinpath("transcript")
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(exist_ok=True)
        
        audio_paths = self._get_sorted_audio_paths()
        results = self._batch_asr(audio_paths)
        
        for i, (path, asr_result) in enumerate(zip(audio_paths, results)):
            chunks = asr_result.get('chunks', [])
            output_path = output_dir.joinpath(f"{Path(path).stem}_transcript.jsonl")
            with open(output_path, 'w') as f:
                current_offset = 0.0
                for chunk in chunks:
                    text = chunk['text']
                    timestamp = chunk['timestamp']
                    start = timestamp[0]
                    end = timestamp[1]
                    if end == 0.0 or end is None:
                        end = 30.0
                    subtitle = {"start": round(start + current_offset, 2), 
                                "end": round(end + current_offset, 2), 
                                "text": text}
                    f.write(json.dumps(subtitle, ensure_ascii=False) + '\n')
                    
                    if end >= 29.9:
                        current_offset += 30.0


if __name__ == "__main__":
    model = WhisperASR(audio_dir="/home/muyun/VScode/project/ASR/data/audio_segment")
    print(model.generate())
