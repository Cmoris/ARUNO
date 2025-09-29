import torchaudio
from torchaudio.transforms import Resample
import torch


class VAD:
    def __init__(self, model_dir=None, device="cuda:0"):
        """
        初始化Silero VAD模型
        
        Args:
            model_dir: 模型保存目录（可选）
        
        Returns:
            model: Silero VAD模型
        """
        self.device = device
        
        if model_dir:
            torch.hub.set_dir(model_dir)
        
        self.model, self.utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False
        )
        
        self.model.to(self.device)
    
    def generate(self, audio_file, threshold=0.5, min_silence_duration=0.5):
        """
        使用Silero VAD模型检测音频中的沉默时间段
        
        Args:
            audio_file: 音频文件路径
            model: Silero VAD模型
            utils: Silero VAD工具函数
            threshold: VAD阈值 (0-1)
            min_silence_duration: 最小沉默持续时间（秒）
        
        Returns:
            list: 沉默时间段列表 [(start_time, end_time), ...]
        """
        (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = self.utils
        
        # 读取音频文件
        wav, sr = torchaudio.load(audio_file)
        
        # 如果是立体声，转换为单声道
        if wav.shape[0] > 1:
            wav = torch.mean(wav, dim=0, keepdim=True)
        
        # 重采样到16000Hz（Silero VAD要求）
        if sr != 16000:
            resampler = Resample(sr, 16000)
            wav = resampler(wav)
            sr = 16000
        
        # 确保是1D张量
        if wav.dim() > 1:
            wav = wav.squeeze()
            
        wav = wav.to(self.device)
        
        
        # 使用Silero VAD检测语音段
        speech_timestamps = get_speech_timestamps(
            wav, 
            self.model, 
            sampling_rate=sr,
            threshold=threshold,
            min_speech_duration_ms=50,  # 最小语音持续时间（毫秒）
            min_silence_duration_ms=min_silence_duration*1000  # 最小沉默持续时间（毫秒）
        )
        
        # 将采样点转换为时间戳（秒）
        speech_segments = []
        for seg in speech_timestamps:
            start_time = seg['start'] 
            end_time = seg['end']
            speech_segments.append((start_time, end_time))
        
        return speech_segments

    

if __name__ == "__main__":
    # audio_dir = "/n/work1/muyun/SemiAutonomous/audiofiles_pure"
    # audio_files = [str(x) for x in Path(audio_dir).glob("*.m4a")]
    # vad = VAD()
    # for audio_file in audio_files:
    #     print(f"{audio_file}: ")
    #     res = vad.generate(audio_file)
    #     print(res)
    
    audio = "/misc/home/muyun/VScode/project/ASR/data/audio/evatioin_trip1.wav"
    vad = VAD()
    res = vad.generate(audio)
    print(res)
    

