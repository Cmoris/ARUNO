from model.ASR_v2 import WhisperASR
from model.translator_contextfree_gpt import TranslatorGPT
from model.translator_contextfree_qwen3_cot import TranslatorQwen3
from model.VAD import VAD
from subtitle import save_subtitle

from pathlib import Path
import os
import numpy as np
import librosa
import soundfile as sf
from typing import List
import json
import yaml
import argparse
from easydict import EasyDict as edict

def load_config():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/config.yaml')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        config_dict = yaml.safe_load(f)
    return edict(config_dict)

def save_audio_to_file(audio_data, sample_rate, file_name):
    # amplified_audio = audio_data * 2
    # amplified_audio = np.clip(amplified_audio, -1.0, 1.0)
    sf.write(file=file_name, data=audio_data, samplerate=sample_rate)
    print(f"Audio saved to {file_name}")
    
def rm_file(audio_save_path, max_files):
    existing_files = [x for x in Path(audio_save_path).glob("*.wav")]
    if len(existing_files) > max_files:
        # Sort by changing time
        existing_files.sort(key=os.path.getmtime)
        # Delete the oldest file
        os.remove(existing_files[0])


def save_transcript_to_jsonl(transcripts:List[dict], file_name):
    with open(file_name, "w") as f:
        for transcript in transcripts:
            data = json.dumps(transcript, ensure_ascii=False)
            print(data)
            f.write(data)
            f.write("\n")
            

class ARUNO:
    # Audio Recognition & Understanding with Neural Output
    def __init__(self):
        self.config = load_config()
        print(self.config)
        self.video_path = self.config.data.video_path
        self.audio_path = self.config.data.audio_path
        self.ass_dir = Path(self.config.output.ass_dir)
        self.name = Path(self.audio_path).stem
        self.output_dir = Path(self.config.output.output_dir)
        self.audio_segment_dir = self.output_dir / "audio_segments"/f"{self.name}"
        self.transcript_dir = self.output_dir / "transcripts"
        self.tanslation_dir = self.output_dir / "translations"
        
        self.audio_segment_dir.mkdir(parents=True, exist_ok=True)
        self.transcript_dir.mkdir(parents=True, exist_ok=True)
        self.tanslation_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_workers = self.config.model.max_workers
        
        self.sample_rate = self.config.data.sample_rate
        
        self.vad = VAD()
        
        self.asr_model = self.config.model.asr
        
        self.translator = TranslatorGPT(
            model_id="gpt-4.1",
            model_type="azure",
            api_key="", # Enter your api key
            api_version="",
            base_url="https://chatgpt-assistant.openai.azure.com/",
            model_name="",
            prompt_template="ja_to_cn_contextfree_cot.jinja2",
            max_tokens=512
        )
    
    def _save_audio_segments(self):
        output_dir = self.audio_segment_dir
        wavsignal, rt = librosa.load(self.audio_path, sr=self.sample_rate)
        self.segments = self.vad.generate(self.audio_path)
        for i , (start, end) in enumerate(self.segments):
            wavseg = wavsignal[start:end]
            save_path = Path(output_dir).joinpath(Path(self.audio_path).stem+f"_{i}.wav")
            save_audio_to_file(wavseg, self.sample_rate, save_path)

    def _save_transcripts(self):
        self.asr = WhisperASR(audio_dir=str(self.audio_segment_dir),
                              model_name=self.asr_model, 
                              language="ja", 
                              max_workers=self.max_workers)
        
        results = self.asr.generate()
        transcripts = []
        for i, (start, end) in enumerate(self.segments):
            time = {"start":start, "end":end}
            results[i].update(**time)
            transcripts.append(results[i])
            
        self.transcripts = sorted(transcripts, key=lambda x: x['start'])
        save_path = self.transcript_dir / f"{self.name}_ja.jsonl"
        save_transcript_to_jsonl(transcripts, save_path)
        
        print(f"[INFO] Saved transcripts to {save_path}")
        
    def _save_translation(self):
        model_raw_output_parts, original_translation = self.translator.generate(self.transcripts)
        sorted_outputs = sorted(model_raw_output_parts, key=lambda x: x[0]['start'])
        translations = [x[0] for x in sorted_outputs]
        contents = []
        # import ipdb; ipdb.set_trace()
        for translation in translations:
            content = translation["content"]
            time = {"start":translation["start"], "end":translation["end"]}
            content.update(**time)
            contents.append(content)
            
        save_path = self.tanslation_dir / f"{self.name}_cn.jsonl"
        save_transcript_to_jsonl(contents, save_path)
        
        print(f"[INFO] Saved translated transcripts to {save_path}")
    
    def main(self):
        self._save_audio_segments()
        
        print("----Audio Segment Complete----")
        
        self._save_transcripts()
        
        print("----Transcript Complete----")
        
        self._save_translation()
        
        print("----Translation Complete----")
        
        cn_file = self.tanslation_dir / f"{self.name}_cn.jsonl"
        ja_file = self.transcript_dir / f"{self.name}_ja.jsonl"
        ass_path = self.ass_dir / f"{self.name}.ass"

        save_subtitle(cn_file=cn_file, ja_file=ja_file, output_path=ass_path)
        
        print("------Complete------")

if __name__ == "__main__":
    # path = "/home/muyun/VScode/project/ASR/data/audio/20250520.wav"
    # output_dir = "/home/muyun/VScode/project/ASR/data/audio_segment/"
    # main(audio_path=path, output_dir=output_dir)
    arn = ARUNO()
    arn.main()