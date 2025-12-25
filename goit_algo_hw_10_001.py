from pulp import LpMaximize, LpProblem, LpVariable, lpSum, LpStatus, value
import matplotlib.pyplot as plt
import numpy as np


def optimize_production():

    # Функція для оптимізації виробництва напоїв
    print("=" * 60)
    print("ОПТИМІЗАЦІЯ ВИРОБНИЦТВА НАПОЇВ")
    print("=" * 60)
    print()
    
    # Оголошення проблеми (максимізація)
    model = LpProblem(name="Виробництво_напоїв", sense=LpMaximize)
    
    # Змінні рішення (кількість кожного продукту)
    x1 = LpVariable(name="Лимонад", lowBound=0, cat="Integer")  # Кількість лимонаду
    x2 = LpVariable(name="Фруктовий_сік", lowBound=0, cat="Integer")  # Кількість фруктового соку
    
    print("ВИХІДНІ ДАНІ:")
    print("Доступні ресурси:")
    print("  - Вода: 100 од.")
    print("  - Цукор: 50 од.")
    print("  - Лимонний сік: 30 од.")
    print("  - Фруктове пюре: 40 од.")
    print()
    
    print("Витрати ресурсів на одиницю продукції:")
    print("  Лимонад: 2 од. води + 1 од. цукру + 1 од. лимонного соку")
    print("  Фруктовий сік: 1 од. води + 2 од. фруктового пюре")
    print()
    
    # Цільова функція: максимізація загальної кількості продуктів
    model += x1 + x2, "Загальна_кількість_продуктів"
    
    # Обмеження ресурсів
    # Обмеження води: 2*лимонад + 1*сік <= 100
    model += 2 * x1 + x2 <= 100, "Обмеження_води"
    
    # Обмеження цукру: 1*лимонад <= 50
    model += x1 <= 50, "Обмеження_цукру"
    
    # Обмеження лимонного соку: 1*лимонад <= 30
    model += x1 <= 30, "Обмеження_лимонного_соку"
    
    # Обмеження фруктового пюре: 2*сік <= 40
    model += 2 * x2 <= 40, "Обмеження_фруктового_пюре"
    
    print("РОЗВ'ЯЗАННЯ МОДЕЛІ...")
    print("-" * 40)
    
    # Розв'язання моделі
    model.solve()
    
    print("Статус розв'язання:", LpStatus[model.status])
    print()
    
    # Вивід результатів
    print("РЕЗУЛЬТАТИ ОПТИМІЗАЦІЇ:")
    print("-" * 40)
    
    results = {}
    for var in model.variables():
        print(f"{var.name}: {var.value()} од.")
        results[var.name] = var.value()
    
    print(f"\nЗагальна кількість продуктів: {value(model.objective)} од.")
    
    # Розрахунок використаних ресурсів
    print("\nВИКОРИСТАННЯ РЕСУРСІВ:")
    print("-" * 40)
    
    water_used = 2 * results["Лимонад"] + 1 * results["Фруктовий_сік"]
    sugar_used = 1 * results["Лимонад"]
    lemon_juice_used = 1 * results["Лимонад"]
    puree_used = 2 * results["Фруктовий_сік"]
    
    resources = [
        ("Вода", water_used, 100),
        ("Цукор", sugar_used, 50),
        ("Лимонний сік", lemon_juice_used, 30),
        ("Фруктове пюре", puree_used, 40)
    ]
    
    for name, used, total in resources:
        utilization = (used / total) * 100
        print(f"{name:<15}: {used:3.0f} / {total:3.0f} од. ({utilization:5.1f}%)")
    
    print()
    print("=" * 60)
    
    return results, model


def sensitivity_analysis(model, results):

    # Аналіз чутливості: як змінюються результати при зміні ресурсів
    print("АНАЛІЗ ЧУТЛИВОСТІ:")
    print("-" * 40)
    
    print("1. Аналіз тіньових цін (shadow prices):")
    print("   Ціна одиниці ресурсу для збільшення виробництва:")
    
    # Тіньові ціни (або двоїсті змінні)
    constraints = model.constraints
    for name, constraint in constraints.items():
        print(f"   {name:<25}: {constraint.pi:5.2f}")
    
    print("\n2. Аналіз залишкових ресурсів:")
    print("   Обмеження, які 'неактивні' (ресурси не використані повністю):")
    
    slack_values = {}
    for name, constraint in constraints.items():
        slack = constraint.slack
        if slack > 0:
            print(f"   {name:<25}: {slack:5.0f} од. незадіяно")
            slack_values[name] = slack
    
    return slack_values


def visualize_results(results, slack_values=None):
    
    # Візуалізація результатів оптимізації
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Графік 1: Виробництво продуктів
    ax1 = axes[0, 0]
    products = list(results.keys())
    quantities = list(results.values())
    
    bars = ax1.bar(products, quantities, color=['yellow', 'orange'])
    ax1.set_title('Оптимальне виробництво продуктів')
    ax1.set_ylabel('Кількість (од.)')
    ax1.set_xlabel('Продукти')
    ax1.grid(True, alpha=0.3)
    
    # Додавання значень над стовпцями
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom')
    
    # Графік 2: Використання ресурсів
    ax2 = axes[0, 1]
    resources = ['Вода', 'Цукор', 'Лимонний\nсік', 'Фруктове\nпюре']
    used = [100 - 2*results["Лимонад"] - results["Фруктовий_сік"], 
            50 - results["Лимонад"],
            30 - results["Лимонад"],
            40 - 2*results["Фруктовий_сік"]]
    available = [100, 50, 30, 40]
    
    x = np.arange(len(resources))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, available, width, label='Доступно', color='lightblue')
    bars2 = ax2.bar(x + width/2, used, width, label='Невикористано', color='lightcoral')
    
    ax2.set_title('Використання ресурсів')
    ax2.set_ylabel('Кількість (од.)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(resources)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Графік 3: Внесок кожного продукту у загальне виробництво
    ax3 = axes[1, 0]
    total = sum(quantities)
    percentages = [q/total*100 for q in quantities]
    
    wedges, texts, autotexts = ax3.pie(percentages, labels=products, autopct='%1.1f%%',
                                       colors=['yellow', 'orange'], startangle=90)
    ax3.set_title('Внесок продуктів у загальне виробництво')
    
    # Графік 4: Обмеження та оптимальна точка
    ax4 = axes[1, 1]
    
    # Обмеження води: 2*x1 + x2 <= 100
    x1_range = np.linspace(0, 50, 100)
    x2_water = 100 - 2*x1_range
    
    # Обмеження цукру: x1 <= 50
    x1_sugar = 50
    
    # Обмеження лимонного соку: x1 <= 30
    x1_lemon = 30
    
    # Обмеження пюре: 2*x2 <= 40 => x2 <= 20
    x2_puree = 20
    
    # Область допустимих рішень
    ax4.fill_between(x1_range, 0, np.minimum(x2_water, x2_puree), alpha=0.3, color='lightgreen')
    
    # Лінії обмежень
    ax4.plot(x1_range, x2_water, 'b-', label='Вода: 2x₁ + x₂ ≤ 100')
    ax4.axvline(x=x1_lemon, color='g', linestyle='--', label='Лимонний сік: x₁ ≤ 30')
    ax4.axvline(x=x1_sugar, color='r', linestyle=':', label='Цукор: x₁ ≤ 50')
    ax4.axhline(y=x2_puree, color='m', linestyle='-.', label='Фруктове пюре: 2x₂ ≤ 40')
    
    # Оптимальна точка
    ax4.plot(results["Лимонад"], results["Фруктовий_сік"], 'ro', markersize=10, label='Оптимальне рішення')
    ax4.annotate(f'({int(results["Лимонад"])}, {int(results["Фруктовий_сік"])})',
                (results["Лимонад"], results["Фруктовий_сік"]),
                textcoords="offset points", xytext=(10,-10), ha='center')
    
    ax4.set_xlim(0, 55)
    ax4.set_ylim(0, 25)
    ax4.set_xlabel('Лимонад (x₁)')
    ax4.set_ylabel('Фруктовий сік (x₂)')
    ax4.set_title('Графічне представлення задачі')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle('Оптимізація виробництва напоїв - Результати аналізу', fontsize=16)
    plt.tight_layout()
    plt.show()


def test_different_scenarios():

    # Тестування різних сценаріїв для перевірки стійкості рішення
    print("\nТЕСТУВАННЯ РІЗНИХ СЦЕНАРІЇВ:")
    print("=" * 40)
    
    scenarios = [
        {"name": "Базовий сценарій", "water": 100, "sugar": 50, "lemon": 30, "puree": 40},
        {"name": "Більше води (+20%)", "water": 120, "sugar": 50, "lemon": 30, "puree": 40},
        {"name": "Більше фруктового пюре", "water": 100, "sugar": 50, "lemon": 30, "puree": 60},
        {"name": "Обмежений лимонний сік", "water": 100, "sugar": 50, "lemon": 20, "puree": 40},
        {"name": "Більше всіх ресурсів", "water": 150, "sugar": 75, "lemon": 45, "puree": 60},
    ]
    
    for scenario in scenarios:
        from pulp import LpMaximize, LpProblem, LpVariable, lpSum, LpStatus, value
        
        model = LpProblem(name=f"Сценарій_{scenario['name']}", sense=LpMaximize)
        
        x1 = LpVariable(name="Лимонад", lowBound=0, cat="Integer")
        x2 = LpVariable(name="Фруктовий_сік", lowBound=0, cat="Integer")
        
        model += x1 + x2
        
        # Додавання обмежень згідно сценарію
        model += 2 * x1 + x2 <= scenario["water"]
        model += x1 <= scenario["sugar"]
        model += x1 <= scenario["lemon"]
        model += 2 * x2 <= scenario["puree"]
        
        model.solve()
        
        if model.status == 1:
            total = value(model.objective)
            lemonade = x1.value()
            juice = x2.value()
            print(f"\n{scenario['name']}:")
            print(f"  Лимонад: {lemonade:.0f}, Фруктовий сік: {juice:.0f}")
            print(f"  Всього продуктів: {total:.0f}")
            print(f"  Використання води: {2*lemonade + juice:.0f}/{scenario['water']}")
        else:
            print(f"\n{scenario['name']}: Немає розв'язку")


def main():
    # Оптимізація виробництва
    results, model = optimize_production()
    
    # Аналіз чутливості
    slack_values = sensitivity_analysis(model, results)
    
    # Візуалізація результатів
    visualize_results(results, slack_values)
    
    # Тестування різних сценаріїв
    test_different_scenarios()
    
    print("\n" + "=" * 60)
    print("АНАЛІЗ ВИКОНАНО УСПІШНО!")
    print("=" * 60)


if __name__ == "__main__":
    main()