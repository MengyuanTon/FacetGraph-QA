import os
import json
from typing import List, Dict, Optional
from utils.api_client import APIClient
from utils.prompt_loader import PromptLoader

# ========== 强制用脚本所在目录（解决路径问题）==========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  
CONFIG_DIR = os.path.join(BASE_DIR, "config")          
PROMPTS_DIR = os.path.join(BASE_DIR, "prompts")        

# -------------------------- 配置加载 --------------------------
def load_config():
    """加载配置文件"""
    # 读取API配置（JSON格式）
    with open(os.path.join(CONFIG_DIR, "api_key.txt"), "r", encoding="utf-8") as f:
        content = f.read()
        try:
            # 尝试解析JSON
            api_config_json = json.loads(content)
            api_config = {
                "BASE_URL": api_config_json.get("url", ""),
                "API_KEY": api_config_json.get("headers", {}).get("Authorization", ""),
                "MODEL_NAME": api_config_json.get("data", {}).get("model", "qwen-turbo")
            }
        except json.JSONDecodeError:
            # 如果不是JSON，按原来的key=value格式解析
            api_config = {}
            for line in content.split('\n'):
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    api_config[key.strip()] = value.strip()

    # 读取知识图谱配置
    with open(os.path.join(CONFIG_DIR, "medicine_url.txt"), "r", encoding="utf-8") as f:
        kg_config = {}
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                key, value = line.split("=", 1)
                kg_config[key.strip()] = value.strip()

    return api_config, kg_config

# -------------------------- 核心流程 --------------------------
class FacetGraphQASystem:
    def __init__(self, api_client: APIClient, prompt_loader: PromptLoader, kg_config: Dict):
        self.api_client = api_client
        self.prompt_loader = prompt_loader
        self.kg_config = kg_config
        self.used_entity_ids = set()  # 用于实体去重

    def get_knowledge_graph_data(self, count: int = 2) -> Optional[List[Dict]]:
        """步骤1：调用知识图谱API获取实体（去重+参数拼接+调试）"""
        # 拼接完整请求URL和参数
        params = {
            "count": int(self.kg_config["DEFAULT_COUNT"]),
            "knowledgeBaseId": int(self.kg_config["KNOWLEDGE_BASE_ID"]),  # 修正为小写l
            "hopCount": int(self.kg_config["HOP_COUNT"]),
            "entityIds": ",".join(map(str, self.used_entity_ids)) if self.used_entity_ids else ""  # 修正为小写l
        }
        
        # 打印调试信息（关键：看请求是否正确）
        full_url = self.kg_config["KG_BASE_URL"]
        print("[KG调试] 请求参数: {}".format(params))
        print("[KG调试] 已用实体ID: {}".format(self.used_entity_ids))

        try:
            # 调用知识图谱API
            kg_data = self.api_client.call_knowledge_graph(full_url, params)
            if not kg_data:
                print("[KG错误] API返回空数据")
                return None
            
            # 打印返回结果（看是否有实体）
            entities = kg_data.get("data", {}).get("entities", [])
            print("[KG成功] 返回实体数量: {}".format(len(entities)))
            
            # 更新已用实体ID，实现去重
            for entity in entities:
                self.used_entity_ids.add(entity["id"])

            return entities
        except Exception as e:
            print("[KG异常] 调用失败: {}".format(str(e)))
            import traceback
            traceback.print_exc()  # 打印完整错误堆栈
            return None

    def generate_questions(self, context: List[Dict]) -> Optional[List[str]]:
        """步骤2：生成问题"""
        prompt = self.prompt_loader.get_prompt("question_creator")
        # 构造context输入
        context_str = json.dumps([{"context": e["description"], "source": e["name"]} for e in context], ensure_ascii=False)
        full_prompt = f"{prompt}\n\n## 输入\ncontext: {context_str}"

        response = self.api_client.call_llm(full_prompt)
        if not response:
            return None

        # 解析JSON数组
        try:
            return json.loads(response)
        except:
            print("问题生成格式错误，重试中...")
            return None

    def generate_facets(self, query: str) -> Optional[List[str]]:
        """步骤3：生成回答角度"""
        prompt = self.prompt_loader.get_prompt("facet_planner")
        full_prompt = f"{prompt}\n\n用户问题：{query}"

        response = self.api_client.call_llm(full_prompt)
        if not response:
            return None

        try:
            return json.loads(response)
        except:
            print("角度生成格式错误，重试中...")
            return None

    def reduce_facets(self, query: str, facets: List[str]) -> Optional[List[str]]:
        """步骤4：角度预处理
        - 如果角度 > 8，使用大模型筛选重要facets
        - 如果角度 > 2 且 < 8，进行一次角度补充
        - 其他不处理
        """
        facet_count = len(facets)
        
        if facet_count > 8:
            prompt = self.prompt_loader.get_prompt("facet_reducer")
            facets_str = json.dumps(facets, ensure_ascii=False)
            full_prompt = "{}\n\n## 输入\n- query：{}\n- facets：{}".format(prompt, query, facets_str)
            response = self.api_client.call_llm(full_prompt)
            if not response:
                return facets
            try:
                return json.loads(response)
            except:
                print("角度筛选格式错误")
                return facets
        
        elif facet_count > 2 and facet_count < 8:
            prompt = "请为这个问题补充更多的回答角度，使总数达到8个以上。\n\n问题：{}\n\n已有角度：\n{}".format(
                query, 
                "\n".join(["{}. {}".format(i+1, f) for i, f in enumerate(facets)])
            )
            response = self.api_client.call_llm(prompt)
            if not response:
                return facets
            try:
                extra_facets = json.loads(response)
                if isinstance(extra_facets, list):
                    return facets + extra_facets
            except:
                pass
            return facets
        
        else:
            return facets

    def generate_facet_answers(self, query: str, facets: List[str], context: List[Dict]) -> Optional[List[Dict]]:
        """步骤5：基于不同角度调用思考模型独立求解
        思考过程放入 <think><facet=角度></facet>中
        """
        prompt_template = self.prompt_loader.get_prompt("FacetGraph_QA_Agent")
        refs_str = json.dumps([{"context": e["description"], "source": e["name"]} for e in context], ensure_ascii=False)
        answers = []

        for facet in facets:
            think_prompt = "{}\n\n## 输入\n- Q：{}\n- facet：{}\n- refs：{}".format(
                prompt_template,
                query,
                facet,
                refs_str
            )
            response = self.api_client.call_llm(think_prompt)
            if response:
                wrapped_answer = "<think><facet={}>{}</facet></think>".format(facet, response)
                answers.append({
                    "planner": facet,
                    "answer": wrapped_answer
                })

        return answers if answers else None

    def detect_redundancy(self, query: str, planners: List[Dict]) -> List[int]:
        """步骤6：冗余判别与去重"""
        prompt = self.prompt_loader.get_prompt("facet_redundancy_detector")
        input_data = json.dumps({"Q": query, "planners": planners}, ensure_ascii=False)
        full_prompt = f"{prompt}\n\n{input_data}"

        response = self.api_client.call_llm(full_prompt)
        if not response:
            return []

        try:
            return json.loads(response)
        except:
            print("冗余判别格式错误，返回空数组")
            return []

    def synthesize_answer(self, query: str, planners: List[Dict]) -> Optional[str]:
        """步骤7：多回答融合"""
        prompt = self.prompt_loader.get_prompt("Multi-Answer_Synthesis_Agent")
        input_data = json.dumps({"Q": query, "planners": planners}, ensure_ascii=False)
        full_prompt = f"{prompt}\n\n{input_data}"

        response = self.api_client.call_llm(full_prompt)
        return response if response else None

    def run_one_round(self) -> Optional[Dict]:
        """执行一轮完整问答"""
        try:  # 新增try
            # 1. 获取知识图谱数据
            kg_data = self.get_knowledge_graph_data()
            if not kg_data:
                print("[X] 步骤1失败：知识图谱返回空")
                return None

            # 2. 生成问题
            questions = self.generate_questions(kg_data)
            if not questions:
                print("[X] 步骤2失败：生成问题为空/解析失败")
                return None
            query = questions[0]  # 取第一个问题
            print("[OK] 步骤2成功：生成问题 - {}...".format(query[:50]))

            # 3. 生成角度
            facets = self.generate_facets(query)
            if not facets:
                print("[X] 步骤3失败：生成角度为空/解析失败")
                return None
            print("[OK] 步骤3成功：生成 {} 个角度".format(len(facets)))

            # 4. 筛选角度
            facets = self.reduce_facets(query, facets)
            if not facets:
                print("[X] 步骤4失败：筛选角度为空/解析失败")
                return None

            # 5. 分角度回答
            facet_answers = self.generate_facet_answers(query, facets, kg_data)
            if not facet_answers:
                print("[X] 步骤5失败：分角度回答为空")
                return None
            print("[OK] 步骤5成功：生成 {} 个角度回答".format(len(facet_answers)))

            # 6. 去重
            redundant_indices = self.detect_redundancy(query, facet_answers)
            filtered_answers = [ans for i, ans in enumerate(facet_answers) if i not in redundant_indices]
            print("[OK] 步骤6成功：去重后保留 {} 个回答".format(len(filtered_answers)))

            # 7. 融合回答
            summary = self.synthesize_answer(query, filtered_answers)
            if not summary:
                print("[X] 步骤7失败：融合回答为空")
                return None

            # 8. 构造单轮输出
            result = {
                "Q": query,
                "planners": filtered_answers,
                "history": [],
                "summary": summary
            }
            print("[OK] 本轮生成成功：{}...".format(query[:50]))
            return result
        
        except Exception as e:  # 新增except
            print("[X] 本轮失败：{}".format(str(e)))
            import traceback
            traceback.print_exc()  # 打印完整错误堆栈
            return None

    def run_multi_round(self, max_rounds: int = 5) -> List[Dict]:
        """执行多轮问答（3-8轮）"""
        history = []
        results = []
        current_round = 0

        while current_round < max_rounds:
            print("\n=== 第 {} 轮问答 ===".format(current_round + 1))
            # 执行一轮
            round_result = self.run_one_round()
            if not round_result:
                print("本轮生成失败，跳过")
                current_round += 1
                continue

            # 更新历史
            round_result["history"] = history.copy()
            history.append({
                "Q": round_result["Q"],
                "A": round_result["summary"]
            })

            results.append(round_result)
            current_round += 1

        return results

# -------------------------- 主函数 --------------------------
if __name__ == "__main__":
    # 加载配置
    api_config, kg_config = load_config()

    # 初始化工具
    api_client = APIClient(
        base_url=api_config["BASE_URL"],
        api_key=api_config["API_KEY"],
        model_name=api_config["MODEL_NAME"]
    )
    prompt_loader = PromptLoader(prompts_dir=PROMPTS_DIR)

    # 初始化系统
    system = FacetGraphQASystem(api_client, prompt_loader, kg_config)

    # 执行多轮问答
    print("开始生成医药多轮问答数据集...")
    multi_round_results = system.run_multi_round(max_rounds=5)  # 可调整为3-8

    # 保存结果
    output_path = "medicine_qa_dataset.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(multi_round_results, f, ensure_ascii=False, indent=2)

    print("\n数据集生成完成，已保存到 {}".format(output_path))