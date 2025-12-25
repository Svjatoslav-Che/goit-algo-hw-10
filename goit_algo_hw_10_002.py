import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as spi
import time
import warnings
warnings.filterwarnings('ignore')


def f(x):
    """
    Функція для інтегрування: f(x) = x^2
    Можна змінити на будь-яку іншу функцію
    """
    return x ** 2


def monte_carlo_integral(f, a, b, n_samples=10000):
    # Обчислення визначеного інтеграла методом Монте-Карло

    # Генеруємо випадкові точки
    x_random = np.random.uniform(a, b, n_samples)
    y_random = np.random.uniform(0, f(b), n_samples)  # припускаємо, що функція зростає на [a,b]
    
    # Обчислюємо площу прямокутника
    rectangle_area = (b - a) * f(b)
    
    # Рахуємо кількість точок під кривою
    points_under_curve = np.sum(y_random <= f(x_random))
    
    # Обчислюємо значення інтеграла
    integral_value = rectangle_area * (points_under_curve / n_samples)
    
    # Обчислюємо стандартну похибку
    fraction_under_curve = points_under_curve / n_samples
    std_error = rectangle_area * np.sqrt(fraction_under_curve * (1 - fraction_under_curve) / n_samples)
    
    # Зберігаємо точки для візуалізації
    points = {
        'x': x_random,
        'y': y_random,
        'under_curve': y_random <= f(x_random)
    }
    
    return integral_value, std_error, points


def analytical_integral(a, b):

    # Аналітичне обчислення інтеграла ∫x² dx від a до b

    # Первісна: F(x) = (1/3)x³
    F = lambda x: (1/3) * x**3
    return F(b) - F(a)


def visualize_function_and_integral(f, a, b, n_samples=10000):
    
    # Візуалізація функції та області інтегрування
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Графік 1: Функція та область інтегрування
    ax1 = axes[0, 0]
    x = np.linspace(a - 0.5, b + 0.5, 400)
    y = f(x)
    
    # Малювання функції
    ax1.plot(x, y, 'r', linewidth=2, label=f'f(x) = x²')
    
    # Заповнення області під кривою
    ix = np.linspace(a, b, 100)
    iy = f(ix)
    ax1.fill_between(ix, iy, color='gray', alpha=0.3, label='Площа інтеграла')
    
    # Налаштування графіка
    ax1.set_xlim([x[0], x[-1]])
    ax1.set_ylim([0, max(y) + 0.1])
    ax1.set_xlabel('x')
    ax1.set_ylabel('f(x)')
    ax1.set_title(f'Графік інтегрування f(x) = x² від {a} до {b}')
    ax1.axvline(x=a, color='gray', linestyle='--')
    ax1.axvline(x=b, color='gray', linestyle='--')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Графік 2: Метод Монте-Карло (точки)
    ax2 = axes[0, 1]
    
    # Виконання методу Монте-Карло для отримання точок
    _, _, points = monte_carlo_integral(f, a, b, n_samples)
    
    # Відображення точок
    points_under = points['under_curve']
    ax2.scatter(points['x'][points_under], points['y'][points_under], 
                color='blue', alpha=0.3, s=1, label='Під кривою')
    ax2.scatter(points['x'][~points_under], points['y'][~points_under], 
                color='red', alpha=0.3, s=1, label='Над кривою')
    
    # Функція
    ax2.plot(x, y, 'k', linewidth=2, label='f(x) = x²')
    ax2.fill_between(ix, iy, color='gray', alpha=0.3)
    
    ax2.set_xlim([a, b])
    ax2.set_ylim([0, f(b)])
    ax2.set_xlabel('x')
    ax2.set_ylabel('f(x)')
    ax2.set_title(f'Метод Монте-Карло (n={n_samples:,})')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Графік 3: Збіжність методу Монте-Карло
    ax3 = axes[1, 0]
    
    # Різні розміри вибірки для тестування збіжності
    sample_sizes = [10, 50, 100, 500, 1000, 5000, 10000, 50000, 100000]
    mc_results = []
    mc_errors = []
    
    for n in sample_sizes:
        result, error, _ = monte_carlo_integral(f, a, b, n)
        mc_results.append(result)
        mc_errors.append(error)
    
    # Аналітичне значення
    analytic_value = analytical_integral(a, b)
    
    ax3.errorbar(sample_sizes, mc_results, yerr=mc_errors, 
                 fmt='o-', capsize=5, label='Монте-Карло ± похибка')
    ax3.axhline(y=analytic_value, color='r', linestyle='--', 
                label=f'Аналітичне: {analytic_value:.6f}')
    
    ax3.set_xscale('log')
    ax3.set_xlabel('Кількість точок (лог. шкала)')
    ax3.set_ylabel('Значення інтеграла')
    ax3.set_title('Збіжність методу Монте-Карло')
    ax3.legend()
    ax3.grid(True, alpha=0.3, which='both')
    
    # Графік: Порівняння методів
    ax4 = axes[1, 1]
    
    # Обчислення різними методами
    methods = ['Аналітичний', 'SciPy quad', 'Монте-Карло\n(n=10,000)', 'Монте-Карло\n(n=100,000)']
    
    # Аналітичний
    analytic_val = analytical_integral(a, b)
    
    # SciPy quad
    quad_result, quad_error = spi.quad(f, a, b)
    
    # Монте-Карло з різною кількістю точок
    mc_10k, mc_err_10k, _ = monte_carlo_integral(f, a, b, 10000)
    mc_100k, mc_err_100k, _ = monte_carlo_integral(f, a, b, 100000)
    
    values = [analytic_val, quad_result, mc_10k, mc_100k]
    errors = [0, quad_error, mc_err_10k, mc_err_100k]
    
    x_pos = np.arange(len(methods))
    bars = ax4.bar(x_pos, values, yerr=errors, capsize=5, 
                   color=['green', 'blue', 'orange', 'red'], alpha=0.7)
    
    # Додавання значень над стовпцями
    for i, (bar, val, err) in enumerate(zip(bars, values, errors)):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.6f}\n±{err:.6f}',
                ha='center', va='bottom', fontsize=9)
    
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(methods, rotation=45, ha='right')
    ax4.set_ylabel('Значення інтеграла')
    ax4.set_title('Порівняння методів інтегрування')
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'Обчислення інтеграла ∫x² dx від {a} до {b}', fontsize=16)
    plt.tight_layout()
    plt.show()


def compare_methods(f, a, b, n_samples_list=None):

    # Детальне порівняння різних методів інтегрування

    if n_samples_list is None:
        n_samples_list = [100, 1000, 10000, 100000, 1000000]
    
    print("=" * 70)
    print("ПОРІВНЯННЯ МЕТОДІВ ІНТЕГРУВАННЯ")
    print("=" * 70)
    print()
    
    # Аналітичний метод
    print("АНАЛІТИЧНИЙ МЕТОД:")
    analytic_val = analytical_integral(a, b)
    print(f"   ∫x² dx від {a} до {b} = (1/3)x³|_({a})^{b}")
    print(f"   = (1/3)*({b})³ - (1/3)*({a})³")
    print(f"   = {analytic_val:.10f}")
    print()
    
    # Метод SciPy quad
    print("МЕТОД SCIPY QUAD:")
    start_time = time.perf_counter()
    quad_result, quad_error = spi.quad(f, a, b)
    quad_time = time.perf_counter() - start_time
    
    print(f"   Результат: {quad_result:.10f}")
    print(f"   Оцінка похибки: {quad_error:.2e}")
    print(f"   Час виконання: {quad_time:.6f} секунд")
    print()
    
    # Метод Монте-Карло з різною кількістю точок
    print("МЕТОД МОНТЕ-КАРЛО:")
    print("   " + "-" * 50)
    print(f"   {'Кількість точок':<15} {'Результат':<20} {'Похибка':<15} {'Час':<10} {'Відносна похибка':<15}")
    print("   " + "-" * 50)
    
    mc_results = []
    for n in n_samples_list:
        start_time = time.perf_counter()
        mc_val, mc_err, _ = monte_carlo_integral(f, a, b, n)
        mc_time = time.perf_counter() - start_time
        
        # Обчислення відносної похибки порівняно з аналітичним значенням
        relative_error = abs(mc_val - analytic_val) / analytic_val * 100
        
        print(f"   {n:<15,} {mc_val:<20.10f} {mc_err:<15.6f} {mc_time:<10.6f} {relative_error:<15.6f}%")
        
        mc_results.append({
            'n_samples': n,
            'value': mc_val,
            'error': mc_err,
            'time': mc_time,
            'relative_error': relative_error
        })
    
    print("   " + "-" * 50)
    print()
    
    # Статистичний аналіз точності
    print("СТАТИСТИЧНИЙ АНАЛІЗ ТОЧНОСТІ:")
    print("   Закон великих чисел: точність ≈ 1/√n")
    
    for result in mc_results:
        n = result['n_samples']
        expected_error = 1 / np.sqrt(n)
        actual_relative = result['relative_error'] / 100
        
        print(f"   n={n:,}: Очікувана похибка ≈ {expected_error:.4f}, "
              f"Фактична похибка = {actual_relative:.4f}")
    
    print()
    
    # Висновки
    print("ВИСНОВКИ:")
    print(f"   • Точне значення: {analytic_val:.10f}")
    print(f"   • SciPy quad:     {quad_result:.10f} (похибка: {quad_error:.2e})")
    
    best_mc = min(mc_results, key=lambda x: x['relative_error'])
    print(f"   • Найкраще Монте-Карло (n={best_mc['n_samples']:,}): {best_mc['value']:.10f}")
    print(f"     Відносна похибка: {best_mc['relative_error']:.6f}%")
    
    print("\n   Переваги методу Монте-Карло:")
    print("   • Працює для складних, багатовимірних інтегралів")
    print("   • Легко паралелізується")
    print("   • Не вимагає знання первісної")
    
    print("\n   Недоліки методу Монте-Карло:")
    print("   • Повільна збіжність (помилка ~ 1/√n)")
    print("   • Потрібна велика кількість точок для високої точності")
    print("   • Випадковість результатів")
    
    print("=" * 70)
    
    return analytic_val, quad_result, mc_results


def test_different_functions():
    
    # Тестування методу Монте-Карло для різних функцій
    
    print("\n" + "=" * 70)
    print("ТЕСТУВАННЯ РІЗНИХ ФУНКЦІЙ")
    print("=" * 70)
    
    test_cases = [
        {
            'name': 'f(x) = x²',
            'func': lambda x: x**2,
            'a': 0,
            'b': 2,
            'analytic': lambda a, b: (1/3)*(b**3 - a**3)
        },
        {
            'name': 'f(x) = sin(x)',
            'func': lambda x: np.sin(x),
            'a': 0,
            'b': np.pi,
            'analytic': lambda a, b: -np.cos(b) + np.cos(a)
        },
        {
            'name': 'f(x) = exp(x)',
            'func': lambda x: np.exp(x),
            'a': 0,
            'b': 1,
            'analytic': lambda a, b: np.exp(b) - np.exp(a)
        },
        {
            'name': 'f(x) = 1/(1+x²)',
            'func': lambda x: 1/(1+x**2),
            'a': 0,
            'b': 1,
            'analytic': lambda a, b: np.arctan(b) - np.arctan(a)
        }
    ]
    
    for case in test_cases:
        print(f"\n{case['name']} на проміжку [{case['a']}, {case['b']}]:")
        print("-" * 50)
        
        # Аналітичне значення
        analytic_val = case['analytic'](case['a'], case['b'])
        print(f"Аналітичне значення: {analytic_val:.6f}")
        
        # SciPy quad
        quad_result, quad_error = spi.quad(case['func'], case['a'], case['b'])
        print(f"SciPy quad:          {quad_result:.6f} (±{quad_error:.2e})")
        
        # Монте-Карло
        mc_result, mc_error, _ = monte_carlo_integral(case['func'], case['a'], case['b'], 100000)
        print(f"Монте-Карло (n=100k): {mc_result:.6f} (±{mc_error:.6f})")
        
        # Відносна похибка
        relative_error = abs(mc_result - analytic_val) / analytic_val * 100
        print(f"Відносна похибка:    {relative_error:.4f}%")
    
    print("=" * 70)


def main():
    
    # Головна функція програми
    
    # Параметри інтегрування
    a = 0  # нижня межа
    b = 2  # верхня межа
    
    print("ОБЧИСЛЕННЯ ВИЗНАЧЕНОГО ІНТЕГРАЛА МЕТОДОМ МОНТЕ-КАРЛО")
    print("=" * 70)
    
    # Візуалізація
    visualize_function_and_integral(f, a, b, n_samples=10000)
    
    # Порівняння методів
    analytic_val, quad_result, mc_results = compare_methods(f, a, b)
    
    # Тестування різних функцій
    test_different_functions()
    
    print("\n" + "=" * 70)
    print("АНАЛІЗ ВИКОНАНО УСПІШНО!")
    print("=" * 70)


if __name__ == "__main__":
    main()