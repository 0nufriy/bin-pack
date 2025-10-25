import numpy as np
import matplotlib.pyplot as plt
import random
import time
from tqdm import tqdm
import pandas as pd
import os


def first_fit(items_order: list, capacity: int) -> tuple[int, list[list[int]]]:
    bins = []
    if not items_order:
        return 0, []

    bins.append([])

    for item_weight in items_order:
        placed = False
        for bin_items in bins:
            if sum(bin_items) + item_weight <= capacity:
                bin_items.append(item_weight)
                placed = True
                break

        if not placed:
            new_bin = [item_weight]
            bins.append(new_bin)

    return len(bins), bins


def parse_binpack_file(filepath: str) -> list[dict]:
    problems = []
    with open(filepath, 'r') as f:
        lines = [line.strip() for line in f.readlines()]

    num_problems = int(lines[0])
    current_line = 1

    for _ in range(num_problems):
        if current_line >= len(lines):
            break
        while not lines[current_line]:
            current_line += 1

        name = lines[current_line].strip()
        current_line += 1

        meta_data = lines[current_line].split()
        capacity = int(meta_data[0])
        num_items = int(meta_data[1])
        optimal_bins = int(meta_data[2])
        current_line += 1

        items = [int(lines[i]) for i in range(current_line, current_line + num_items)]
        current_line += num_items

        problems.append({
            "name": name,
            "capacity": capacity,
            "n_items": num_items,
            "optimal_bins": optimal_bins,
            "items": items
        })
    return problems


class ACOSolver:
    def __init__(self, n_ants: int, n_iterations: int, alpha: float, beta: float, rho: float, q: int = 100):
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q = q

    def solve(self, problem: dict) -> tuple[int, list[int], list[float]]:
        items = problem['items']
        capacity = problem['capacity']
        n_items = len(items)

        pheromones = np.ones((n_items, n_items))
        heuristics = np.array([w for w in items])

        best_cost = float('inf')
        best_order = None
        convergence_history = []
        try:
            print(f"\nSolving problem: {problem['name']} ({problem['n_items']} items, capacity {problem['capacity']})")
        except:
            print(f"\nSolving problem: {problem['name']}")
        iterator = tqdm(range(self.n_iterations), desc=f"ACO for {problem['name']}", leave=False)
        for i in iterator:
            all_ant_orders = []

            for _ in range(self.n_ants):
                order = self._build_ant_solution(n_items, pheromones, heuristics)
                all_ant_orders.append(order)

            pheromones *= (1 - self.rho)

            current_iteration_best = float('inf')
            for order in all_ant_orders:
                items_in_order = [items[i] for i in order]
                cost, _ = first_fit(items_in_order, capacity)

                if cost < current_iteration_best:
                    current_iteration_best = cost

                if cost < best_cost:
                    best_cost = cost
                    best_order = order

                pheromone_deposit = self.q / cost
                for j in range(n_items - 1):
                    start_node = order[j]
                    end_node = order[j + 1]
                    pheromones[start_node][end_node] += pheromone_deposit

            iterator.set_postfix({"best": best_cost, "iter_best": current_iteration_best})
            convergence_history.append(best_cost)

        best_items_order = [items[i] for i in best_order] if best_order else []
        return best_cost, best_items_order, convergence_history

    def _build_ant_solution(self, n_items: int, pheromones: np.ndarray, heuristics: np.ndarray) -> list[int]:
        order = []
        unvisited = list(range(n_items))

        current = random.choice(unvisited)
        order.append(current)
        unvisited.remove(current)

        while unvisited:
            probabilities = []
            for next_node in unvisited:
                pheromone = pheromones[current][next_node] ** self.alpha
                heuristic = heuristics[next_node] ** self.beta
                probabilities.append(pheromone * heuristic)

            sum_probs = sum(probabilities)
            if sum_probs == 0:
                next_node = random.choice(unvisited)
            else:
                probabilities = [p / sum_probs for p in probabilities]
                next_node = np.random.choice(unvisited, p=probabilities)

            order.append(next_node)
            unvisited.remove(next_node)
            current = next_node

        return order


def plot_convergence(history: list[float], problem_name: str, output_dir: str):
    plt.figure(figsize=(10, 6))
    plt.plot(history, marker='o', linestyle='-', color='b')
    plt.title(f'Збіжність алгоритму ACO для задачі {problem_name}')
    plt.xlabel('Ітерація')
    plt.ylabel('Найкраща знайдена кількість контейнерів')
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, f'convergence_{problem_name}.png'))
    plt.close()


def visualize_packing(packing_result: list[list[int]], capacity: int, problem_name: str, output_dir: str):
    num_bins = len(packing_result)

    fig, ax = plt.subplots(figsize=(12, 7))

    unique_items = sorted(list(set(item for bin_list in packing_result for item in bin_list)))
    colors = plt.cm.viridis(np.linspace(0, 1, len(unique_items)))
    item_colors = {item: color for item, color in zip(unique_items, colors)}

    for i, bin_items in enumerate(packing_result):
        bottom = 0
        for item in sorted(bin_items, reverse=True):
            ax.bar(i, item, bottom=bottom, color=item_colors.get(item, 'gray'))
            ax.text(i, bottom + item / 2, str(item), ha='center', va='center', color='white', fontsize=8, weight='bold')
            bottom += item

    ax.set_xticks(range(num_bins))
    ax.set_xticklabels([f'Бін {i + 1}\n({sum(b)}/{capacity})' for i, b in enumerate(packing_result)], rotation=45)
    ax.set_ylabel('Місткість')
    ax.set_title(f'Результат пакування для задачі {problem_name}')
    ax.axhline(y=capacity, color='r', linestyle='--', label=f'Місткість = {capacity}')
    ax.legend([plt.Rectangle((0, 0), 1, 1, color='r', ls='--')], [f'Місткість = {capacity}'])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'packing_{problem_name}.png'))
    plt.close()


if __name__ == "__main__":
    DATA_FILE = "binpack1.txt"
    OUTPUT_DIR = "results"

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    N_ANTS = 20
    N_ITERATIONS = 100
    ALPHA = 1.0
    BETA = 2.0
    RHO = 0.1

    try:
        problems = parse_binpack_file(DATA_FILE)
        print(f"Завантажено {len(problems)} задач з файлу '{DATA_FILE}'.")
    except FileNotFoundError:
        print(f"Помилка: Файл '{DATA_FILE}' не знайдено.")
        exit()
    except Exception as e:
        print(f"Помилка при читанні файлу: {e}")
        exit()

    results_data = []

    for target_problem in problems:
        solver = ACOSolver(n_ants=N_ANTS, n_iterations=N_ITERATIONS, alpha=ALPHA, beta=BETA, rho=RHO)

        start_time = time.time()
        best_cost, best_order, history = solver.solve(target_problem)
        end_time = time.time()

        print("\n" + "=" * 50)
        print("           РЕЗУЛЬТАТИ РОБОТИ АЛГОРИТМУ")
        print("=" * 50)
        print(f"Задача: \t\t{target_problem['name']}")
        print(f"Відомий оптимум: \t{target_problem['optimal_bins']} контейнерів")
        print(f"Знайдено алгоритмом: \t{best_cost} контейнерів")
        deviation = ((best_cost - target_problem['optimal_bins']) / target_problem['optimal_bins']) * 100
        print(f"Відхилення від оптимуму: {deviation:.2f}%")
        print(f"Час виконання: \t\t{end_time - start_time:.2f} секунд")
        print("=" * 50)

        results_data.append({
            "Задача": target_problem['name'],
            "Оптимальна к-сть бінів": target_problem['optimal_bins'],
            "Знайдена к-сть бінів": best_cost,
            "Відхилення (%)": f"{deviation:.2f}",
            "Час виконання (с)": f"{end_time - start_time:.2f}"
        })

        plot_convergence(history, target_problem['name'], OUTPUT_DIR)

    df = pd.DataFrame(results_data)
    excel_path = os.path.join(OUTPUT_DIR, "aco_results.xlsx")
    df.to_excel(excel_path, index=False, engine='openpyxl')
    print(f"\nУсі результати було успішно збережено у файл: {excel_path}")


    print("\nГенерація візуалізації пакування для малого прикладу...")
    small_problem_for_viz = {
        "name": "example", "capacity": 10, "items": [7, 5, 4, 3, 6, 2, 5]
    }
    small_solver = ACOSolver(n_ants=10, n_iterations=20, alpha=1.0, beta=2.0, rho=0.1)
    s_cost, s_order, _ = small_solver.solve(small_problem_for_viz)
    _, s_packing = first_fit(s_order, small_problem_for_viz['capacity'])
    visualize_packing(s_packing, small_problem_for_viz['capacity'], small_problem_for_viz['name'], OUTPUT_DIR)
    print(f"Візуалізацію пакування для прикладу збережено: {os.path.join(OUTPUT_DIR, f'packing_example.png')}")