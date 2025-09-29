import pysubs2
import json
from pathlib import Path
from typing import Optional, List, Dict, Union
from dataclasses import dataclass

@dataclass
class SubtitleStyle:
    """字幕样式配置"""
    name: str = "Default"
    fontsize: float = 40.0
    fontname: str = "Arial"
    primary_color: str = "&H00FFFFFF"  # 白色 (AABBGGRR格式)
    secondary_color: str = "&H000000FF"  # 蓝色
    outline_color: str = "&H00000000"   # 黑色
    back_color: str = "&H00000000"      # 黑色
    bold: bool = False
    italic: bool = False
    underline: bool = False
    strikeout: bool = False
    outline: float = 2.0
    shadow: float = 1.0
    alignment: int = 2  # 2 = 居中底部
    margin_l: int = 10
    margin_r: int = 10
    margin_v: int = 10

class SubtitleGenerator:
    """字幕生成器类 - 支持自定义样式"""
    
    def __init__(self, default_style: Optional[SubtitleStyle] = None):
        """
        初始化字幕生成器
        
        Args:
            default_style: 默认字幕样式
        """
        self.default_style = default_style or SubtitleStyle()
    
    def _load_subtitles(self, file_path: Union[str, Path]) -> List[Dict]:
        """加载字幕文件"""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"字幕文件不存在: {file_path}")
            
        subtitles = []
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if line:
                        try:
                            subtitle = json.loads(line)
                            subtitles.append(subtitle)
                        except json.JSONDecodeError as e:
                            raise json.JSONDecodeError(
                                f"第{line_num}行JSON格式错误: {e.msg}", 
                                e.doc, 
                                e.pos
                            )
        except Exception as e:
            raise Exception(f"读取文件 {file_path} 时出错: {str(e)}")
            
        return subtitles
    
    def _setup_style(self, subs: pysubs2.SSAFile, style_config: SubtitleStyle) -> None:
        """
        设置字幕样式
        
        Args:
            subs: SSA文件对象
            style_config: 样式配置
        """
        if style_config.name not in subs.styles:
            subs.styles[style_config.name] = pysubs2.SSAStyle()
        
        style = subs.styles[style_config.name]
        style.fontsize = style_config.fontsize
        style.fontname = style_config.fontname
        style.primarycolor = pysubs2.Color.from_string(style_config.primary_color)
        style.secondarycolor = pysubs2.Color.from_string(style_config.secondary_color)
        style.outlinecolor = pysubs2.Color.from_string(style_config.outline_color)
        style.backcolor = pysubs2.Color.from_string(style_config.back_color)
        style.bold = style_config.bold
        style.italic = style_config.italic
        style.underline = style_config.underline
        style.strikeout = style_config.strikeout
        style.outline = style_config.outline
        style.shadow = style_config.shadow
        style.alignment = style_config.alignment
        style.marginl = style_config.margin_l
        style.marginr = style_config.margin_r
        style.marginv = style_config.margin_v
    
    def _add_subtitles_to_ssa(self, subs: pysubs2.SSAFile, subtitles: List[Dict], 
                             style_name: str, text_field: str = "translation") -> None:
        """
        将字幕添加到SSA文件中
        
        Args:
            subs: SSA文件对象
            subtitles: 字幕列表
            style_name: 样式名称
            text_field: 文本字段名
        """
        for subtitle in subtitles:
            try:
                start_ms = int(subtitle["start"])
                end_ms = int(subtitle["end"])
                text = subtitle.get(text_field, "")
                
                # 处理文本格式（支持简单的HTML标签）
                formatted_text = self._format_text(text)
                
                event = pysubs2.SSAEvent(
                    start=start_ms, 
                    end=end_ms, 
                    text=formatted_text,
                    style=style_name
                )
                subs.append(event)
            except (KeyError, ValueError, TypeError) as e:
                raise ValueError(f"字幕数据格式错误: {subtitle}, 错误: {str(e)}")
    
    def _format_text(self, text: str) -> str:
        """
        格式化文本（简单的HTML标签转ASS标签）
        
        Args:
            text: 原始文本
            
        Returns:
            格式化后的文本
        """
        # 简单的HTML标签转换为ASS标签
        replacements = {
            '<b>': '{\\b1}',
            '</b>': '{\\b0}',
            '<i>': '{\\i1}',
            '</i>': '{\\i0}',
            '<u>': '{\\u1}',
            '</u>': '{\\u0}',
        }
        
        formatted_text = text
        for old, new in replacements.items():
            formatted_text = formatted_text.replace(old, new)
            
        return formatted_text
    
    def generate_subtitle(self, 
                         cn_file: Union[str, Path], 
                         ja_file: Optional[Union[str, Path]] = None,
                         output_path: Union[str, Path] = "output.ass",
                         cn_style: Optional[SubtitleStyle] = None,
                         ja_style: Optional[SubtitleStyle] = None) -> None:
        """
        生成字幕文件
        
        Args:
            cn_file: 中文字幕文件路径
            ja_file: 日文字幕文件路径（可选）
            output_path: 输出文件路径
            cn_style: 中文字幕样式（可选）
            ja_style: 日文字幕样式（可选）
        """
        try:
            # 加载字幕
            cn_subtitles = self._load_subtitles(cn_file)
            ja_subtitles = []
            if ja_file is not None:
                ja_subtitles = self._load_subtitles(ja_file)
            
            # 创建SSA文件
            subs = pysubs2.SSAFile()
            
            # 设置中文字幕样式
            cn_style_config = cn_style or self.default_style
            cn_style_config.name = "Chinese"
            self._setup_style(subs, cn_style_config)
            
            # 设置日文字幕样式（如果需要）
            if ja_subtitles and ja_style:
                ja_style_config = ja_style
                ja_style_config.name = "Japanese"
                self._setup_style(subs, ja_style_config)
            elif ja_subtitles:
                # 使用中文字幕样式作为日文字幕样式
                ja_style_config = cn_style_config
                ja_style_config.name = "Japanese"
                self._setup_style(subs, ja_style_config)
            
            # 添加字幕
            self._add_subtitles_to_ssa(subs, cn_subtitles, "Chinese", "translation")
            if ja_subtitles:
                self._add_subtitles_to_ssa(subs, ja_subtitles, "Japanese", "text")
            
            # 保存文件
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            subs.save(str(output_path))
            
            print(f"字幕文件已保存到: {output_path}")
            
        except Exception as e:
            raise Exception(f"生成字幕文件失败: {str(e)}")


def create_preset_style(name: str = "Default") -> SubtitleStyle:
    """
    创建预设样式
    
    Args:
        name: 样式名称
        
    Returns:
        SubtitleStyle对象
    """
    styles = {
        "white_bold": SubtitleStyle(
            name=name,
            fontsize=40.0,
            fontname="Arial",
            primary_color="&H00FFFFFF",  # 白色
            outline_color="&H00000000",  # 黑色边框
            outline=2.0,
            bold=True
        ),
        "yellow_outline": SubtitleStyle(
            name=name,
            fontsize=36.0,
            fontname="SimHei",
            primary_color="&H0000FFFF",  # 黄色
            outline_color="&H00000000",  # 黑色边框
            outline=3.0,
            shadow=1.0
        ),
        "dual_top_bottom": SubtitleStyle(
            name=name,
            fontsize=32.0,
            fontname="Microsoft YaHei",
            primary_color="&H00FFFFFF",  # 白色
            outline_color="&H00000000",  # 黑色
            outline=1.5,
            alignment=2,  # 底部居中
            margin_v=30
        )
    }
    return styles.get("white_bold", SubtitleStyle(name=name))


def save_subtitle(cn_file: Union[str, Path], 
                  ja_file: Optional[Union[str, Path]] = None,
                  output_path: Union[str, Path] = "output.ass",
                  cn_style: Optional[SubtitleStyle] = None,
                  ja_style: Optional[SubtitleStyle] = None) -> None:
    """
    生成字幕文件（函数接口）
    
    Args:
        cn_file: 中文字幕文件路径
        ja_file: 日文字幕文件路径（可选）
        output_path: 输出文件路径
        cn_style: 中文字幕样式
        ja_style: 日文字幕样式
    """
    generator = SubtitleGenerator()
    generator.generate_subtitle(cn_file, ja_file, output_path, cn_style, ja_style)


# 使用示例
if __name__ == "__main__":
    # 创建自定义样式
    chinese_style = SubtitleStyle(
        name="Chinese",
        fontsize=42.0,
        fontname="Microsoft YaHei",
        primary_color="&H00FFFFFF",      # 白色
        outline_color="&H00000000",      # 黑色边框
        outline=2.5,
        shadow=1.0,
        bold=True,
        alignment=2                      # 底部居中
    )
    
    japanese_style = SubtitleStyle(
        name="Japanese",
        fontsize=30.0,
        fontname="MS PGothic",
        primary_color="&H00FFFF00",      # 黄色
        outline_color="&H00000000",      # 黑色边框
        outline=1.5,
        italic=True,
        alignment=2                      # 底部居中
    )
    
    # 方式1：使用类接口（推荐）
    try:
        generator = SubtitleGenerator()
        generator.generate_subtitle(
            cn_file="chinese_subtitles.json",
            ja_file="japanese_subtitles.json",
            output_path="styled_dual_language.ass",
            cn_style=chinese_style,
            ja_style=japanese_style
        )
    except Exception as e:
        print(f"错误: {e}")
    
    # 方式2：使用函数接口
    try:
        save_subtitle(
            cn_file="chinese_subtitles.json",
            output_path="chinese_only.ass",
            cn_style=chinese_style
        )
    except Exception as e:
        print(f"错误: {e}")
    
    # 方式3：使用预设样式
    preset_style = create_preset_style("MyStyle")
    try:
        save_subtitle(
            cn_file="chinese_subtitles.json",
            ja_file="japanese_subtitles.json",
            output_path="preset_style.ass",
            cn_style=preset_style
        )
    except Exception as e:
        print(f"错误: {e}")