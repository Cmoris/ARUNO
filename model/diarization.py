from pyannote.audio import Pipeline
from pathlib import Path
import subprocess

def format_time(seconds):
    """将秒数格式化为HH:MM:SS.sss"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

def cut_video_ffmpeg(input_path, output_dir, start_times, end_times):
    Path(output_dir).mkdir(exist_ok=True)
    output_name = "_".join(Path(input_path).stem.split("_")[:-3])
    for i, (start_time, end_time) in enumerate(zip(start_times, end_times)):
        output_path = Path(output_dir).joinpath(str(output_name) + f"_{i}.wav")
        start = format_time(start_time)
        end = format_time(end_time)
        print(f"Start:{start}-----End:{end}")
        cmd = [
            "ffmpeg", "-i", input_path,
            "-ss", str(start), "-to", str(end),
            output_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"Saved: {output_path}")

pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    use_auth_token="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")

# send pipeline to GPU (when available)
import torch
pipeline.to(torch.device("cuda"))

# apply pretrained pipeline
audio_path = "/home/muyun/VScode/project/ASR/data/audio_segments/evatioin_trip1_27.wav"
diarization = pipeline(audio_path)

# print the result
start_times, end_times = [], []
for turn, _, speaker in diarization.itertracks(yield_label=True):
    print(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}")
    start_times.append(turn.start)
    end_times.append(turn.end)

output_dir = "/home/muyun/VScode/project/ASR/data/try"
cut_video_ffmpeg(audio_path, output_dir, start_times, end_times)
    
# start=0.2s stop=1.5s speaker_0
# start=1.8s stop=3.9s speaker_1
# start=4.2s stop=5.7s speaker_0
# ...