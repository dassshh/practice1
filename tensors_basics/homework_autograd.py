import torch
import math
### 2.1 Простые вычисления с градиентами (8 баллов)
# Создайте тензоры x, y, z с requires_grad=True
# Вычислите функцию: f(x,y,z) = x^2 + y^2 + z^2 + 2*x*y*z
# Найдите градиенты по всем переменным
# Проверьте результат аналитически

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)
z = torch.tensor(4.0, requires_grad=True)

# Вычисляем функцию
f = x**2 + y**2 + z**2 + 2*x*y*z
print(f"x = {x.item()}, y = {y.item()}, z = {z.item()}")
print(f"f(x,y,z) = {f.item()}")

# Считаем градиенты 
f.backward()

# Выводим градиенты
print(f"\nГрадиенты:")
print(f"df/dx = {x.grad.item()}")
print(f"df/dy = {y.grad.item()}")
print(f"df/dz = {z.grad.item()}")

# Аналитическая проверка:
# df/dx = 2x + 2yz = 2*2 + 2*3*4 = 4 + 24 = 28
# df/dy = 2y + 2xz = 2*3 + 2*2*4 = 6 + 16 = 22
# df/dz = 2z + 2xy = 2*4 + 2*2*3 = 8 + 12 = 20
print(f"\nАналитическая проверка:")
print(f"df/dx = 2x + 2yz = {2*x.item() + 2*y.item()*z.item()}")
print(f"df/dy = 2y + 2xz = {2*y.item() + 2*x.item()*z.item()}")
print(f"df/dz = 2z + 2xy = {2*z.item() + 2*x.item()*y.item()}")
print()


### 2.2 Градиент функции потерь (9 баллов)
# Реализуйте функцию MSE (Mean Squared Error):
# MSE = (1/n) * Σ(y_pred - y_true)^2
# где y_pred = w * x + b (линейная функция)
# Найдите градиенты по w и b

torch.manual_seed(42)
X = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
Y_true = torch.tensor([2.5, 4.0, 6.5, 8.0, 10.5])

# Параметры модели с requires_grad=True
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

print(f"Начальные значения: w = {w.item()}, b = {b.item()}")

# Прямой проход: y_pred = w*x + b
Y_pred = w * X + b

# MSE = (1/n) * Σ(y_pred - y_true)^2
n = len(X)
mse = torch.sum((Y_pred - Y_true) ** 2) / n
print(f"MSE = {mse.item():.4f}")

# Обратное распространение
mse.backward()

print(f"\nГрадиенты:")
print(f"dMSE/dw = {w.grad.item():.4f}")
print(f"dMSE/db = {b.grad.item():.4f}")

# Аналитическая проверка:
# dMSE/dw = (2/n) * Σ(y_pred - y_true) * x
# dMSE/db = (2/n) * Σ(y_pred - y_true)
errors = Y_pred - Y_true
analytic_dw = (2 / n) * torch.sum(errors * X)
analytic_db = (2 / n) * torch.sum(errors)

print(f"\nАналитическая проверка:")
print(f"dMSE/dw = {analytic_dw.item():.4f}")
print(f"dMSE/db = {analytic_db.item():.4f}")
print()


### 2.3 Цепное правило (8 баллов)
# Реализуйте составную функцию: f(x) = sin(x^2 + 1)
# Найдите градиент df/dx
# Проверьте результат с помощью torch.autograd.grad

# Аналитически: df/dx = cos(x^2 + 1) * 2x (цепное правило)
x_val = 1.5
x = torch.tensor(x_val, requires_grad=True)

# Прямой проход
inner = x**2 + 1           # внутренняя функция: u = x^2 + 1
f = torch.sin(inner)       # внешняя функция: f = sin(u)

print(f"x = {x.item()}")
print(f"f(x) = sin(x^2 + 1) = {f.item():.4f}")

# Градиент через backward()
f.backward()
print(f"\nГрадиент df/dx (через backward): {x.grad.item():.4f}")

# Проверка через torch.autograd.grad 
x2 = torch.tensor(x_val, requires_grad=True)
f2 = torch.sin(x2**2 + 1)
grad_auto = torch.autograd.grad(f2, x2)[0]
print(f"Градиент df/dx (через autograd.grad): {grad_auto.item():.4f}")

# Аналитическая проверка: df/dx = cos(x^2 + 1) * 2x
analytic_grad = math.cos(x_val**2 + 1) * 2 * x_val
print(f"Градиент df/dx (аналитически): {analytic_grad:.4f}")

print(f"\nЦепное правило: d/dx[sin(u)] = cos(u) * du/dx")
print(f"где u = x^2 + 1, du/dx = 2x")
print(f"Итого: df/dx = cos(x^2 + 1) * 2x")
print()

if __name__ == "__main__":
    print("Задание 2 выполнено")