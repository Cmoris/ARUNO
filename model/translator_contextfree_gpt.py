import json
import re
import math
import gevent
from gevent.pool import Pool
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from openai import AzureOpenAI
from prompt import get_prompt, get_template


class TranslatorGPT():
    """
    Multiple-binary-classification prompt model.
    """
    def __init__(
        self,
        model_id=None,
        model_type="openai",
        api_key=None,
        base_url=None,
        api_version=None,
        model_name=None,
        prompt_template: str = None,
        max_tokens: int = 512,
        prompt_dir: str = None
    ):
        """
        Args:
        prompt_lang: 'en' or 'zh'
        extra_args: {
            temperature: float
            guided_output: bool Default: False, outlines output structure data.
        }
        """
        self.model_id = model_id
        self.api_key = api_key
        self.base_url = base_url
        if model_name:
            self.model_name = model_name
        else:
            self.model_name = model_id
        if model_type == "azure":
            self.client = AzureOpenAI(
                api_key=self.api_key, azure_endpoint=self.base_url, api_version=api_version)
        elif model_type == "openai":
            self.client = OpenAI(
                api_key=self.api_key, base_url=self.base_url
            )
        else:
            raise ValueError
        self.prompt_template = get_template(prompt_template, prompt_dir)
        self.max_tokens = max_tokens
        self.num_parallel = 5
        self.pool_size = 5

    @staticmethod
    def postprocess_text(output_content):
        # 尝试直接解析整个响应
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
    
    def get_result(self, completion):
        try:
            reasoning_content = completion.choices[0].message.reasoning_content
        except:
            reasoning_content = None
        content = completion.choices[0].message.content
        content = TranslatorGPT.postprocess_text(content)
        
        return {"content":content, "info": "success","reasoning content": reasoning_content}

    def _generate(self, texts:list, system_message:str):
        pool = Pool(self.pool_size)
        greenlets = [
            pool.spawn(self.generate_translation, texts[i], system_message)
            for i in range(len(texts))
        ]
        gevent.joinall(greenlets, timeout=2, raise_error=True)
        output_list = [g.value for g in greenlets]
        if not output_list:
            raise RuntimeError("No output for model! Please contact the maintainer!")
        for i in range(3):
            if None in output_list:
                print(f"Some output is None! Retrying for {i} times")
                output_list = [self.generate_translation(texts[i], system_message) if output_list[i] is None else output for i, output  in enumerate(output_list)]

        return output_list
    
    def generate_translation(self, text:str, system_message:str):
        # import ipdb; ipdb.set_trace()
        time = {"start":text["start"], "end":text["end"]}
        user_message = text["text"]
        completion_tokens, prompt_tokens = 0, 0
        try:
            completion = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": user_message}
                    ],
                    max_tokens=self.max_tokens,
                    temperature=0
                )
            completion_tokens = completion.usage.completion_tokens
            prompt_tokens = completion.usage.prompt_tokens
            
            output_dict = self.get_result(completion)
            output_dict.update(**time)
        except Exception as e:
            print(f"Failed to predict for translation {text}, {e}")
            output_dict = {"start" : text["start"], "end" : text["end"], "content":{"translation":"None"}, "info": "failed", "reasoning content": "None"}

        return output_dict, completion_tokens, prompt_tokens
    
    def generate_parallel(self, texts:list, system_message:str):
        segment_size = math.ceil(len(texts)/self.num_parallel)
        output_items = []
        with ThreadPoolExecutor(max_workers=self.num_parallel) as executor:
            futures = [
                executor.submit(self._generate, texts[i:i+segment_size], system_message)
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
        placeholders = {'texts':transcripts}
        system_prompt = get_prompt(self.prompt_template, placeholders=placeholders)
        output_items = self.generate_parallel(transcripts, system_message=system_prompt)
        for item in output_items:
            model_raw_output_parts.append(item)
            item = item[0]
            if item['info'] == 'failed':
                error_count += 1

            translations.append(item['content'])
        # if error_count >= 5:
        #     raise RuntimeError("Multiple error happended while predicting, please check the service status")
        return model_raw_output_parts, translations

