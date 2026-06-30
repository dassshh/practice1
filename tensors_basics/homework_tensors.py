import torch
### 1.1 Создание тензоров (7 баллов)
# - Тензор размером 3x4, заполненный случайными числами от 0 до 1
tensor_random = torch.rand(3, 4)
print(f"Случайный тензор 3x4:\n{tensor_random}\n")

# - Тензор размером 2x3x4, заполненный нулями
tensor_zeros = torch.zeros(2, 3, 4)
print(f"Тензор нулей 2x3x4: {tensor_zeros}\n")

# - Тензор размером 5x5, заполненный единицами
tensor_ones = torch.ones(5, 5)
print(f"Тензор единиц 5x5:\n{tensor_ones}\n")

# - Тензор размером 4x4 с числами от 0 до 15 (используйте reshape)
tensor_reshaped = torch.arange(16).reshape(4, 4)
print(f"Тензор 4x4:\n{tensor_reshaped}\n")

### 1.2 Операции с тензорами (6 баллов)
# Дано: тензор A размером 3x4 и тензор B размером 4x3
# Выполните:
# - Транспонирование тензора A
# - Матричное умножение A и B
# - Поэлементное умножение A и транспонированного B
# - Вычислите сумму всех элементов тензора A
A = torch.rand(3, 4)
B = torch.rand(4, 3)
print(f"Тензор A (3x4):\n{A}\n")
print(f"Тензор B (4x3):\n{B}\n")

A_T = A.T
print(f"Транспонированный A (4x3):\n{A_T}\n")

matmul_result = torch.matmul(A, B)
print(f"Матричное умножение A и B (3x3):\n{matmul_result}\n")

elementwise = A * B.T
print(f"Поэлементное умножение A * B.T (3x4):\n{elementwise}\n")

sum_A = A.sum()
print(f"Сумма всех элементов A: {sum_A.item():.4f}\n")

### 1.3 Индексация и срезы (6 баллов)
# Создайте тензор размером 5x5x5
# Извлеките:
# - Первую строку
# - Последний столбец
# - Подматрицу размером 2x2 из центра тензора
# - Все элементы с четными индексами

tensor_3d = torch.rand(5, 5, 5)
print(f"Тензор 3D формы: {tensor_3d}\n")

first_row = tensor_3d[0, 0, :] 
print(f"Первая строка (5 элементов): {first_row}\n")

last_col = tensor_3d[:, :, -1]  
print(f"Последний столбец (форма {last_col}):\n{last_col}\n")

center_2d = tensor_3d[2, 1:3, 1:3] 
print(f"Подматрица 2x2 из центра:\n{center_2d}\n")

even_elements = tensor_3d[::2, ::2, ::2]
print(f"Элементы с четными индексами (форма {even_elements}):\n{even_elements}\n")


### 1.4 Работа с формами (6 баллов)
# Создайте тензор размером 24 элемента
# Преобразуйте его в формы:
# - 2x12
# - 3x8
# - 4x6
# - 2x3x4
# - 2x2x2x3

base_tensor = torch.arange(24)
print(f"Исходный тензор (24 элемента): {base_tensor}\n")

shapes = [(2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3)]

for shape in shapes:
    reshaped = base_tensor.reshape(shape)
    print(f"Форма {shape}:")
    print(reshaped)
    print()


if __name__ == "__main__":
    print("Задание 1 выполнено")