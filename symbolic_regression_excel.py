"""
符号回归 - Excel数据拟合工具
读取Excel文件中的x,y数据，自动拟合出数学表达式
"""

import random
import math
import copy
import pandas as pd
import argparse
import sys
from datetime import datetime

# ==================== 基础配置 ====================
FUNCTIONS = [
    ('+', 2, lambda a, b: a + b),
    ('-', 2, lambda a, b: a - b),
    ('*', 2, lambda a, b: a * b),
    ('/', 2, lambda a, b: a / b if abs(b) > 1e-6 else 1.0),
    ('**', 2, lambda a, b: abs(a) ** b),
    ('cos', 1, lambda a: math.cos(a)),
    ('log', 1, lambda a: math.log(abs(a)) if abs(a) > 1e-6 else 0),
    ('sin', 1, lambda a: math.sin(a)),
    ('exp', 1, lambda a: math.exp(a) if a < 20 else 1e6),
]

FUNC_MAP = {f[0]: (f[1], f[2]) for f in FUNCTIONS}
TERMINALS = ['x']  # 只使用x作为输入变量
CONST_RANGE = (-5.0, 5.0)


# ==================== 表达式树类 ====================
class Tree:
    def __init__(self):
        self.data = None
        self.left = None
        self.right = None

    def is_leaf(self):
        return self.left is None

    def evaluate(self, vars_dict):
        """计算表达式的值"""
        if self.is_leaf():
            if isinstance(self.data, str) and self.data in vars_dict:
                return vars_dict[self.data]
            else:
                return float(self.data)

        nargs, fn = FUNC_MAP[self.data]
        if nargs == 1:
            return fn(self.left.evaluate(vars_dict))
        else:
            return fn(self.left.evaluate(vars_dict), self.right.evaluate(vars_dict))

    def to_string(self):
        """转换为字符串表达式"""
        if self.is_leaf():
            return str(self.data)

        nargs = FUNC_MAP[self.data][0]
        if nargs == 1:
            return f"{self.data}({self.left.to_string()})"
        else:
            return f"({self.left.to_string()} {self.data} {self.right.to_string()})"

    def depth(self):
        """计算树深度"""
        if self.is_leaf():
            return 0
        nargs = FUNC_MAP[self.data][0]
        if nargs == 1:
            return 1 + self.left.depth()
        else:
            return 1 + max(self.left.depth(), self.right.depth())

    def size(self):
        """计算节点数"""
        if self.is_leaf():
            return 1
        nargs = FUNC_MAP[self.data][0]
        if nargs == 1:
            return 1 + self.left.size()
        else:
            return 1 + self.left.size() + self.right.size()

    def copy(self):
        """深拷贝"""
        return copy.deepcopy(self)


# ==================== 基础函数 ====================
def random_terminal():
    """随机生成终点"""
    if random.random() < 0.6:
        return random.choice(TERMINALS)
    else:
        return round(random.uniform(*CONST_RANGE), 5)


def random_func():
    """随机选择函数"""
    return random.choice(FUNCTIONS)[0]


def grow_tree(max_depth):
    """Grow方法生成随机树"""
    node = Tree()
    if max_depth == 0:
        node.data = random_terminal()
        return node

    if random.random() < 0.6:
        node.data = random_func()
        node.left = grow_tree(max_depth - 1)
        if FUNC_MAP[node.data][0] == 2:
            node.right = grow_tree(max_depth - 1)
    else:
        node.data = random_terminal()

    return node


def full_tree(max_depth):
    """Full方法生成满树"""
    node = Tree()
    if max_depth == 0:
        node.data = random_terminal()
        return node

    node.data = random_func()
    node.left = full_tree(max_depth - 1)
    if FUNC_MAP[node.data][0] == 2:
        node.right = full_tree(max_depth - 1)

    return node


def init_population(pop_size, max_depth):
    """初始化种群"""
    population = []
    for i in range(pop_size):
        depth = 2 + (i % (max_depth - 1))
        if i % 2 == 0:
            population.append(grow_tree(depth))
        else:
            population.append(full_tree(depth))
    return population


# ==================== 数据加载 ====================
def load_excel_data(file_path):
    """从Excel文件加载数据

    Args:
        file_path: Excel文件路径

    Returns:
        (data, targets): 数据列表和目标值列表
    """
    try:
        df = pd.read_excel(file_path)

        # 检查列数
        if len(df.columns) < 2:
            raise ValueError("Excel文件至少需要2列数据")

        # 提取前两列
        x_col = df.columns[0]
        y_col = df.columns[1]

        x_values = df[x_col].tolist()
        y_values = df[y_col].tolist()

        # 转换为所需格式
        data = []
        targets = []

        for i in range(len(x_values)):
            x = float(x_values[i])
            y = float(y_values[i])
            data.append({'x': x, 'y': y})
            targets.append(y)

        print(f"✓ 成功加载数据: {len(data)} 个样本")
        print(f"  X范围: [{min(x_values):.4f}, {max(x_values):.4f}]")
        print(f"  Y范围: [{min(y_values):.4f}, {max(y_values):.4f}]")

        return data, targets

    except FileNotFoundError:
        print(f"✗ 错误: 找不到文件 '{file_path}'")
        sys.exit(1)
    except Exception as e:
        print(f"✗ 错误: 读取Excel文件失败 - {e}")
        sys.exit(1)


# ==================== 适应度函数 ====================
def fitness(tree, data, targets):
    """计算适应度"""
    error_sum = 0.0
    for i in range(len(data)):
        try:
            pred = tree.evaluate(data[i])
            if math.isnan(pred) or math.isinf(pred):
                pred = 1e6
            error_sum += (pred - targets[i]) ** 2
        except:
            error_sum += 1e12

    rmse = math.sqrt(error_sum / len(data))
    return 1.0 / (1.0 + rmse)


# ==================== 遗传操作 ====================
def tournament_select(population, fitnesses, size=3):
    """锦标赛选择"""
    candidates = random.sample(range(len(population)), size)
    best_idx = max(candidates, key=lambda i: fitnesses[i])
    return population[best_idx].copy()


def crossover(parent1, parent2, max_depth=6):
    """子树交叉"""
    child1 = parent1.copy()
    child2 = parent2.copy()

    def collect_nodes(tree):
        nodes = [tree]
        if not tree.is_leaf():
            nodes.extend(collect_nodes(tree.left))
            if tree.right is not None:
                nodes.extend(collect_nodes(tree.right))
        return nodes

    nodes1 = collect_nodes(child1)
    nodes2 = collect_nodes(child2)

    if len(nodes1) > 1 and len(nodes2) > 1:
        node1 = random.choice(nodes1)
        node2 = random.choice(nodes2)

        node1.data, node2.data = node2.data, node1.data
        node1.left, node2.left = node2.left, node1.left
        node1.right, node2.right = node2.right, node1.right

        if child1.depth() > max_depth:
            child1 = parent1.copy()
        if child2.depth() > max_depth:
            child2 = parent2.copy()

    return child1, child2


def mutate(tree, max_depth=6):
    """变异"""
    mutant = tree.copy()

    def collect_nodes(t):
        nodes = [t]
        if not t.is_leaf():
            nodes.extend(collect_nodes(t.left))
            if t.right is not None:
                nodes.extend(collect_nodes(t.right))
        return nodes

    nodes = collect_nodes(mutant)
    node = random.choice(nodes)

    new_subtree = grow_tree(2)
    node.data = new_subtree.data
    node.left = new_subtree.left
    node.right = new_subtree.right

    return mutant


# ==================== 主算法 ====================
def symbolic_regression(data, targets, pop_size=5000, generations=50, max_depth=6, verbose=True):
    """符号回归主函数"""

    if verbose:
        print("=" * 70)
        print("符号回归 - 数据拟合")
        print("=" * 70)
        print(f"样本数量: {len(data)}")
        print(f"种群大小: {pop_size}")
        print(f"迭代次数: {generations}")
        print(f"最大深度: {max_depth}")
        print("=" * 70)
        print()

    # 初始化种群
    population = init_population(pop_size, max_depth)

    best_ever = None
    best_fitness_ever = -1
    history = []

    for gen in range(generations):
        # 计算适应度
        fitnesses = [fitness(tree, data, targets) for tree in population]

        # 找到最优个体
        best_idx = fitnesses.index(max(fitnesses))
        if fitnesses[best_idx] > best_fitness_ever:
            best_fitness_ever = fitnesses[best_idx]
            best_ever = population[best_idx].copy()

        history.append(best_fitness_ever)

        # 输出进度
        if verbose and gen % 10 == 0:
            print(f"第 {gen:3d} 代 | 最优适应度: {best_fitness_ever:.6f} | "
                  f"表达式: {best_ever.to_string()[:50]}...")

        # 提前终止
        if best_fitness_ever >= 0.9999:
            if verbose:
                print(f"\n第 {gen} 代达到目标，提前结束！")
            break

        # 生成新一代
        new_population = [population[best_idx].copy()]

        while len(new_population) < pop_size:
            r = random.random()

            if r < 0.9:  # 交叉
                p1 = tournament_select(population, fitnesses)
                p2 = tournament_select(population, fitnesses)
                c1, c2 = crossover(p1, p2, max_depth)
                new_population.append(c1)
                if len(new_population) < pop_size:
                    new_population.append(c2)

            elif r < 0.95:  # 变异
                p = tournament_select(population, fitnesses)
                new_population.append(mutate(p, max_depth))

            else:  # 复制
                p = tournament_select(population, fitnesses)
                new_population.append(p)

        population = new_population

    if verbose:
        print()
        print("=" * 70)
        print("拟合完成")
        print("=" * 70)

    return best_ever, best_fitness_ever, history

# 董淑爻 202414281005

# ==================== 结果输出 ====================
def print_results(best_tree, best_fitness, data, targets, history):
    """输出详细结果"""

    print()
    print("=" * 70)
    print("拟合结果")
    print("=" * 70)
    print(f"最优适应值: {best_fitness:.8f}")
    print(f"最优表达式: {best_tree.to_string()}")
    print(f"表达式节点数: {best_tree.size()}")
    print(f"树深度: {best_tree.depth()}")
    print(f"迭代次数: {len(history)}")
    print()

    # 计算误差统计
    predictions = [best_tree.evaluate(d) for d in data]
    errors = [abs(p - t) for p, t in zip(predictions, targets)]

    print("误差统计:")
    print(f"  平均误差: {sum(errors)/len(errors):.6f}")
    print(f"  最大误差: {max(errors):.6f}")
    print(f"  最小误差: {min(errors):.6f}")
    print()

    # 显示部分样本
    print("样本验证 (显示前10个):")
    print(f"{'No.':>6} {'x':>12} {'y(实际)':>12} {'y(预测)':>12} {'误差':>12}")
    print("-" * 60)

    for i in range(min(10, len(data))):
        x = data[i]['x']
        y_actual = targets[i]
        y_pred = predictions[i]
        error = errors[i]
        print(f"{i+1:>6} {x:>12.4f} {y_actual:>12.4f} {y_pred:>12.4f} {error:>12.6f}")

    print()

    # 收敛过程
    print("收敛过程 (每10代):")
    step = max(1, len(history) // 10)
    for i in range(0, len(history), step):
        print(f"  第 {i:3d} 代: 适应度 = {history[i]:.6f}")


def save_results_to_file(best_tree, best_fitness, data, targets, history, output_file):
    """保存结果到文件"""

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("符号回归拟合结果报告\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"最优适应值: {best_fitness:.8f}\n")
        f.write(f"最优表达式: {best_tree.to_string()}\n")
        f.write(f"表达式节点数: {best_tree.size()}\n")
        f.write(f"树深度: {best_tree.depth()}\n")
        f.write(f"迭代次数: {len(history)}\n\n")

        # 计算误差统计
        predictions = [best_tree.evaluate(d) for d in data]
        errors = [abs(p - t) for p, t in zip(predictions, targets)]

        f.write("误差统计:\n")
        f.write(f"  平均误差: {sum(errors)/len(errors):.6f}\n")
        f.write(f"  最大误差: {max(errors):.6f}\n")
        f.write(f"  最小误差: {min(errors):.6f}\n\n")

        f.write("样本验证:\n")
        f.write(f"{'No.':>6} {'x':>12} {'y(实际)':>12} {'y(预测)':>12} {'误差':>12}\n")
        f.write("-" * 60 + "\n")

        for i in range(len(data)):
            x = data[i]['x']
            y_actual = targets[i]
            y_pred = predictions[i]
            error = errors[i]
            f.write(f"{i+1:>6} {x:>12.4f} {y_actual:>12.4f} {y_pred:>12.4f} {error:>12.6f}\n")

        f.write("\n收敛过程:\n")
        for i, fit in enumerate(history):
            if i % 10 == 0:
                f.write(f"  第 {i:3d} 代: 适应度 = {fit:.6f}\n")

    print(f"✓ 结果已保存到: {output_file}")


# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser(description='符号回归 - Excel数据拟合工具')
    parser.add_argument('excel_file', help='Excel文件路径（第一列x，第二列y）')
    parser.add_argument('-p', '--pop-size', type=int, default=5000, help='种群大小（默认5000）')
    parser.add_argument('-g', '--generations', type=int, default=50, help='迭代次数（默认50）')
    parser.add_argument('-d', '--max-depth', type=int, default=6, help='最大树深度（默认6）')
    parser.add_argument('-s', '--seed', type=int, default=None, help='随机种子')
    parser.add_argument('-o', '--output', help='结果输出文件路径（文本格式）')
    parser.add_argument('-q', '--quiet', action='store_true', help='静默模式，减少输出')

    args = parser.parse_args()

    # 设置随机种子
    if args.seed is not None:
        random.seed(args.seed)
        print(f"随机种子: {args.seed}")

    # 加载数据
    data, targets = load_excel_data(args.excel_file)

    # 运行符号回归
    best_tree, best_fitness, history = symbolic_regression(
        data, targets,
        pop_size=args.pop_size,
        generations=args.generations,
        max_depth=args.max_depth,
        verbose=not args.quiet
    )

    # 输出结果
    print_results(best_tree, best_fitness, data, targets, history)

    # 保存结果到文件
    if args.output:
        save_results_to_file(best_tree, best_fitness, data, targets, history, args.output)
    else:
        # 默认保存
        default_output = args.excel_file.replace('.xlsx', '_result.txt').replace('.xls', '_result.txt')
        save_results_to_file(best_tree, best_fitness, data, targets, history, default_output)


if __name__ == "__main__":
    main()
