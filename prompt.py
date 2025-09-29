import jinja2

prompt_template_dir = "/misc/home/muyun/VScode/project/ASR/asr/templates"


def get_template(prompt_name: str, prompt_dir: str = None):
    """
    Get prompt from template
    :param prompt_name: name of the prompt
    :param prompt_dir: directory where the prompt templates are stored
    :return: template
    """
    if prompt_dir is None:
        prompt_dir = prompt_template_dir
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(prompt_dir))
    template = env.get_template(prompt_name)
    return template


def get_prompt(template, placeholders):
    """
    :param template:
    :param placeholders: dict = None,
    :return: prompt
    """
    prompt = template.render(placeholders)
    return prompt

if __name__=='__main__':
    import os
    import string
    import random
    record = {"task_description": "根据对话内容，提取关键信息。", "info_title": "不满原因", "info_description": "客户对于扫地机器人上下水的上门安装服务不满的原因", "choices": [{"value": "未安装好", "description": "师傅未将机器完全安装好"}, {"value": "没有不满意地方", "description": "客户表示没有不满意地方"}, {"value": "安装不美观", "description": "客户表示机器安装的不美观"}, {"value": "物流时间久", "description": "客户表示机器的物流时间久"}, {"value": "安装完后未带走垃圾", "description": "客户反馈师傅清理没做到位，如安装完后未带走垃圾"}, {"value": "安装后未调试", "description": "客户表示师傅安装后未调试"}, {"value": "未教使用/讲解不全面仔细", "description": "客户表示师傅未教导如何使用或者时讲解不全面仔细"}, {"value": "漏水", "description": "客户反映机器有漏水的情况"}, {"value": "刮蹭/划伤机器", "description": "客户表示师傅安装时刮蹭或划伤了机器"}, {"value": "预约安装比较难", "description": "客户表示预约安装比较难"}, {"value": "配件收费/额外配件", "description": "客户表示安装时配件收费或师傅额外推荐或要求配件"}, {"value": "着急要评价", "description": "客户表示师傅着急要评价"}, {"value": "师傅沟通不顺畅", "description": "客户表示与师傅沟通不顺畅"}, {"value": "专业能力差", "description": "客户表示师傅对产品不够了解，知识储备不足，或安装不熟练"}, {"value": "售后体验", "description": "客户表示对售后不满"}, {"value": "机器体验", "description": "客户反馈机器体验差或者机器本身有问题"}, {"value": "未理线", "description": "客户表示师傅安装后未理线"}, {"value": "未带工牌/穿鞋套", "description": "客户表示师傅未带工牌/穿鞋套"}, {"value": "安装完无法使用", "description": "客户表示安装完无法使用"}, {"value": "师傅不细心", "description": "客户表示师傅在安装过程中不细心，或者因不细心导致错误"}, {"value": "态度不好/没耐心/不热情", "description": "客户表示师傅态度不好/没耐心或不热情"}, {"value": "无法联网", "description": "客户表示机器安装完无法联网，或是师傅安装时未给配网"}, {"value": "未按意愿安装", "description": "客户表示师傅未按自己意愿安装"}, {"value": "自己安装", "description": "客户表示最后是自己想办法安装的"}, {"value": "安装比较匆忙", "description": "客户表示师傅安装比较匆忙"}, {"value": "未说原因", "description": "客户表达不满但未说原因或原因不能理解"}, {"value": "未及时联系/未按约定时间上门", "description": "客户反映师傅未及时联系或未按约定时间上门"}, {"value": "未在现场", "description": "客户表示自己本人未在现场"}, {"value": "配件/工具未带齐全", "description": "客户表示师傅在上门时配件或工具未携带齐全"}, {"value": "安装慢", "description": "客户表示师傅安装慢，花费时间久"}, {"value": "未使用", "description": "客户表示机器安装完还未使用"}, {"value": "未给建图", "description": "客户表示师傅未给建图"}], "text": "客服：诶~您好，这里是【石头科技】的智能语音回访助手，看到您完成了石头产品的上下水安装服务，方便问一下您对哪方面有不满意吗？\n客户：嗯|嗯|嗯，真实性还有那个师傅，有点厨宝安装的时候会磕碰到那些机器", "label": ["刮蹭/划伤机器"]}
    rare_words = list(string.ascii_lowercase) + list(string.ascii_uppercase)
    random.shuffle(rare_words)
    choices = record["choices"]
    record["choices"] = [{"value": value, "description": c["description"]} for c, value in zip(choices, rare_words)]
    print(record)
    template = get_template("costar_en_alphabet.jinja2")
    prompt = get_prompt(template, record)
    print(prompt)