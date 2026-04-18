import os
from typing import Dict

class PromptLoader:
    def __init__(self, prompts_dir: str = "prompts"):
        self.prompts_dir = prompts_dir
        self.prompts: Dict[str, str] = {}
        self._load_all_prompts()

    def _load_all_prompts(self):
        """加载所有提示词文件"""
        prompt_files = [
            "question_creator.txt",
            "facet_planner.txt",
            "facet_reducer.txt",
            "facet_redundancy_detector.txt",
            "FacetGraph_QA_Agent.txt",
            "Multi-Answer_Synthesis_Agent.txt"
        ]

        for file in prompt_files:
            file_path = os.path.join(self.prompts_dir, file)
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8") as f:
                    self.prompts[file.replace(".txt", "")] = f.read()
            else:
                print(f"警告：提示词文件 {file} 不存在")

    def get_prompt(self, prompt_name: str) -> str:
        """获取指定提示词"""
        return self.prompts.get(prompt_name, "")