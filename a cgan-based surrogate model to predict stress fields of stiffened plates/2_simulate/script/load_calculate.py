import pandas as pd
import numpy as np
from openpyxl import Workbook
from openpyxl.utils import get_column_letter

from lhs_main import transformed_samples


df = pd.read_csv(r'E:\transformed_data.csv')

matrix_size = 96
region_size = 48
half_region = region_size // 2


def scale_x_coordinate(value, old_min=0, old_max=1000, new_min=0, new_max=95):
    return new_min + (value - old_min) * (new_max - new_min) / (old_max - old_min)


def scale_y_coordinate(value, old_min=0, old_max=1000, new_min=95, new_max=0):
    return new_min + (value - old_min) * (new_max - new_min) / (old_max - old_min)


def scale_intensity(value, old_min=0.05, old_max=0.3, new_min=0, new_max=1):
    return new_min + (value - old_min) * (new_max - new_min) / (old_max - old_min)


for idx, row in df.iterrows():
    intensity_matrix = np.zeros((matrix_size, matrix_size))

    center_x = scale_x_coordinate(row['Var1'])
    center_y = scale_y_coordinate(row['Var2'])
    intensity = scale_intensity(row['Var3'])

    x_start = int(round(center_x - half_region))
    x_end = x_start + region_size
    y_start = int(round(center_y - half_region))
    y_end = y_start + region_size

    x_start = max(0, min(x_start, matrix_size - region_size))
    x_end = min(matrix_size, x_start + region_size)
    y_start = max(0, min(y_start, matrix_size - region_size))
    y_end = min(matrix_size, y_start + region_size)

    for i in range(y_start, y_end):
        for j in range(x_start, x_end):
            intensity_matrix[i, j] = intensity

    wb = Workbook()
    ws = wb.active
    ws.title = f"Sample_{idx}"

    for i in range(matrix_size):
        for j in range(matrix_size):
            col_letter = get_column_letter(j + 1)
            ws[f'{col_letter}{i + 1}'] = intensity_matrix[i, j]

    output_path = rf'E:\load_input_{idx}.xlsx'
    wb.save(output_path)