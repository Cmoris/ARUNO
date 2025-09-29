from openai import OpenAI
from openai import AzureOpenAI
from prompt import get_prompt, get_template

class TranslatorGPT:
    def __init__(self,
        model_id=None,
        model_type="openai",
        api_key=None,
        base_url=None,
        api_version=None,
        model_name=None,
        prompt_template: str = None,
        prompt_dir: str = None
        ):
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
        
    def get_result(self, completion):
        try:
            reasoning_content = completion.choices[0].message.reasoning_content
        except:
            reasoning_content = None
        content = completion.choices[0].message.content
        
        return {"content":content, "info": "success","reasoning content": reasoning_content}
        
    def generate(self, text):
        system_message = get_prompt(self.prompt_template, placeholders={})
        user_message = "直接输出翻译：" + text
        try:
            completion = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": user_message}
                    ],
                    temperature=0
                )
            completion_tokens = completion.usage.completion_tokens
            prompt_tokens = completion.usage.prompt_tokens
            
            output_dict = self.get_result(completion)
        except Exception as e:
            print(f"Failed to predict for translation {text}, {e}")
            output_dict = {"content":{"translation":"None"}, "info": "failed", "reasoning content": "None"}

        return output_dict, completion_tokens, prompt_tokens

