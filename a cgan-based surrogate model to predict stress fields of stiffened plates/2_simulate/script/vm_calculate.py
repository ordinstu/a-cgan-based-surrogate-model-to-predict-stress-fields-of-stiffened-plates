import pandas as pd
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from openpyxl import Workbook
from openpyxl.utils import get_column_letter


for k in range(1000):
    df = pd.read_csv(fr'E:\element_stress_{k}.csv')

    df_filtered = df[(df['Element'] >= 501) & (df['Element'] <= 10600)].copy()


    def calculate_mises_stress(row):
        s11 = row['S11']
        s22 = row['S22']
        s33 = row['S33']
        s12 = row['S12']
        s13 = row['S13']
        s23 = row['S23']

        term1 = (s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2
        term2 = 6 * (s12 ** 2 + s23 ** 2 + s13 ** 2)
        mises = np.sqrt(0.5 * (term1 + term2))
        return mises


    df_filtered.loc[:, 'Mises'] = df_filtered.apply(calculate_mises_stress, axis=1)

    rows = 100
    cols = 101
    mises_matrix = np.zeros((rows, cols))

    element_ids = np.arange(501, 10601).reshape(rows, cols)

    for i in range(rows):
        for j in range(cols):
            element_id = element_ids[i, j]
            mises_value = df_filtered[df_filtered['Element'] == element_id]['Mises']
            if not mises_value.empty:
                mises_matrix[i, j] = mises_value.values[0]
            else:
                mises_matrix[i, j] = 0

    x = np.linspace(0, 1, cols)
    y = np.linspace(0, 1, rows)
    f = RegularGridInterpolator((y, x), mises_matrix, method='nearest')

    x_new = np.linspace(0, 1, 96)
    y_new = np.linspace(0, 1, 96)
    X, Y = np.meshgrid(x_new, y_new)
    points = np.vstack((Y.ravel(), X.ravel())).T
    mises_matrix_resized = f(points).reshape(96, 96)

    wb = Workbook()
    ws = wb.active
    ws.title = "Mises Stress"

    for i in range(96):
        for j in range(96):
            col_letter = get_column_letter(j + 1)
            ws[f'{col_letter}{i + 1}'] = mises_matrix_resized[i, j]

    wb.save(fr'E:\mises_stress_output_{k}.xlsx')