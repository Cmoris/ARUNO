import torch
import math
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt import get_prompt, get_template


class TranslatorQwen3():
    def __init__(self, 
                model_name,
                prompt_template: str = 'ja_to_cn_cot.jinja2',
                max_tokens: int = 2048,
                prompt_dir: str = None,
                context_length = 5
                ):
        
    # load the tokenizer and the model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto"
        )
        
        self.prompt_template = get_template(prompt_template, prompt_dir)
        self.max_tokens = max_tokens
        self.num_parallel = 1
        self.context_length = context_length
    @staticmethod
    def postprocess_text(output_content):
        # try to 
        try:
            return json.loads(output_content)
        except json.JSONDecodeError:
            # 如果直接解析失败，尝试提取第一个有效的JSON对象
            try:
                # 使用正则表达式匹配第一个完整的JSON对象
                pattern = r'\{(?:[^{}]|(?:\{[^{}]*\}))*\}'
                match = re.search(pattern, output_content)
                if match:
                    return json.loads(match.group(0))
                else:
                    raise ValueError(f"无法在响应中找到JSON对象: {output_content}")
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON解析错误: {e}, 响应内容: {output_content}")
        
    def get_result(self, output_ids):
        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        content = TranslatorQwen3.postprocess_text(content)
        return {"content":content, "info": "success", "thinking content": thinking_content}
    
    def _generate(self, texts:list):
        output_list = []
        for i, text in enumerate(texts):
            start_index = max(0, i - self.context_length)
            placeholder = {"texts":texts[start_index:i]}
            system_message = get_prompt(self.prompt_template, placeholders=placeholder)
            output_list.append(self.generate_translation(text, system_message))
        return output_list
    
    def generate_translation(self, text, system_message):
        time = {"start":text["start"], "end":text["end"]}
        user_message = text["text"]
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        # conduct text completion
        generated_ids = self.model.generate(
            **model_inputs,
            max_new_tokens=self.max_tokens
        )
        output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

        output_dict = self.get_result(output_ids)
        output_dict.update(**time)
        return output_dict
    
    def generate_parallel(self, texts:list):
        segment_size = math.ceil(len(texts)/self.num_parallel)
        output_items = []
        with ThreadPoolExecutor(max_workers=self.num_parallel) as executor:
            futures = [
                executor.submit(self._generate, texts[i:i+segment_size])
                for i in range(0, len(texts), segment_size)
            ]
            
            for future in as_completed(futures):
                output_texts = future.result()
                output_items.extend(output_texts)
        
        return output_items
    
    def generate(self, transcripts):
        translations = []
        model_raw_output_parts = []
        error_count = 0
        output_items = self.generate_parallel(transcripts)
        for item in output_items:
            model_raw_output_parts.append(item)
            if item['info'] == 'failed':
                error_count += 1

            translations.append(item['content'])
        if error_count >= 5:
                raise RuntimeError("Multiple error happended while predicting, please check the service status")
        return model_raw_output_parts, translations
        
if __name__ == "__main__":
    model_name = "Qwen/Qwen3-8B"
    transcript = [{"text": "どうもこんばんは", "start": 3440, "end": 6420},
{"text": "もう結構お久しぶりなんじゃないですかの日曜日", "start": 7290, "end": 11440},
{"text": "どうもどうも待ってましたやりたかったずっと", "start": 13420, "end": 16640},
{"text": "こんばんは中西アルノです", "start": 18160, "end": 20850},
{"text": "みんな元気?", "start": 23600, "end": 25290},
{"text": "本当ねもうバースデーライブ終わって", "start": 26190, "end": 29490},
{"text": "はや二日", "start": 30420, "end": 32000},
{"text": "っていう感じなんですけど本当にね全身が痛くてすごいもう", "start": 34140, "end": 39930},
{"text": "なかなかないってぐらいもう", "start": 40990, "end": 43590},
{"text": "全身のありとあらゆるところが痛い", "start": 44240, "end": 47150},
{"text": "バスラありがとう本当楽しかったよ", "start": 52070, "end": 55680},
{"text": "えーじゃあまずとりあえずねやるべきことだけ", "start": 56410, "end": 60430},
{"text": "先にやっておきましょう", "start": 60710, "end": 62310},
{"text": "まず", "start": 63180, "end": 64030},
{"text": "まずこれは前回メンバーからの宿題", "start": 64970, "end": 67830},
{"text": "がなおから来てます 富里奈央ちゃん", "start": 69980, "end": 73010},
{"text": "じゃん!", "start": 73570, "end": 74400},
{"text": "こちら", "start": 75870, "end": 76600},
{"text": "夏に行きたいところはどこ?", "start": 77750, "end": 80020},
{"text": "プンプンしながらこのプンプンしながらってなんだろうどういうことだ", "start": 80370, "end": 84670},
{"text": "どういうことだと思うあの", "start": 86190, "end": 88850},
{"text": "怒りながら行きたい場所を言うってことを", "start": 89130, "end": 91970},
{"text": "ということだ", "start": 94770, "end": 96020},
{"text": "ご視聴ありがとうございました", "start": 99540, "end": 100150},
{"text": "海過去ガチギレみたいなことを", "start": 102170, "end": 105470}]
    model = TranslatorQwen3(model_name=model_name)
    model_raw_output_parts, translations = model.generate(transcript)
    print(model_raw_output_parts)
    print(translations)