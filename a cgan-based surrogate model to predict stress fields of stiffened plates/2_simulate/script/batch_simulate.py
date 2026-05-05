from abaqus import *
from abaqusConstants import *
from caeModules import *
from driverUtils import executeOnCaeStartup
import odbAccess
import csv
import numpy as np
import os
executeOnCaeStartup()

# 设置工作目录
os.chdir(r"E:\%\batch_simulate")

openMdb(pathName=r'E:\%\batch_simulate\1.cae')

data_list = []  # 用于存储CSV文件中的数据
with open('transformed_data.csv', 'r') as csvfile:
    # 创建一个CSV读取器
    reader = csv.reader(csvfile)
    # 跳过标题行
    next(reader)
    for row in reader:
        data_list.append(row)
data_iterator = iter(data_list)
# 根据LHS采样结果
for k in range(3):

    row = next(data_iterator, None)
    var1, var2, var3 = row
    x1 = float(var1)
    y1 = float(var2)
    p1 = float(var3)

    ##########################################################################
    a = mdb.models['Model-1'].rootAssembly

    # 改变加载位置
    a.translate(instanceList=('Part-2-1',), vector=(-x1, 0.0, -y1))

    # 设置加载量
    s1 = a.instances['Part-2-1'].faces
    side2Faces1 = s1.getSequenceFromMask(mask=('[#1 ]',), )
    region = regionToolset.Region(side2Faces=side2Faces1)
    mdb.models['Model-1'].Pressure(name='Load-1', createStepName='Step-1',
                                   region=region, distributionType=UNIFORM, field='', magnitude=-p1,
                                   amplitude=UNSET)

    #####################   提交作业   #####################################################
    Jobname = f"Job"
    mdb.Job(name=Jobname, model='Model-1', description='', type=ANALYSIS,
            atTime=None, waitMinutes=0, waitHours=0, queue=None, memory=95,
            memoryUnits=PERCENTAGE, getMemoryFromAnalysis=True,
            explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE, echoPrint=OFF,
            modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, userSubroutine='',
            scratch='E:\\Temp', resultsFormat=ODB, numThreadsPerMpiProcess=0,
            numCpus=4, numDomains=4, numGPUs=1)
    mdb.jobs[Jobname].writeInput(consistencyChecking=OFF)
    mdb.jobs[Jobname].submit(consistencyChecking=OFF)
    mdb.jobs[Jobname].waitForCompletion()  # 等待job完成


    print(f'Job_{k}已完成，开始提取')
    ####################   提取结果   #####################################################
    # 打开 odb 文件
    odb = odbAccess.openOdb(f'Job.odb')
    step = odb.steps['Step-1']  # 根据实际步骤名称修改
    last_frame = step.frames[-1]
    instance = odb.rootAssembly.instances[f'STIFFENED_PANEL-1']  # 根据实际实例名称修改

    # 获取节点场输出
    stress_field = last_frame.fieldOutputs['S']
    disp_field = last_frame.fieldOutputs['U']
    stress_nodes = stress_field.values
    disp_nodes = disp_field.values
    original_nodes = instance.nodes

    # 提取节点数据 (原有功能)
    results_data = []
    for i in range(len(original_nodes)):
        node = original_nodes[i]
        node_label = node.label
        x, y, z = node.coordinates
        u_data = disp_nodes[i].data
        u1 = u_data[0]
        u2 = u_data[1]
        u3 = u_data[2]
        results_data.append(
            [node_label, x, y, z, u1, u2, u3])

    # 保存节点数据到 CSV
    with open(f'results_{k}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['Node', 'X', 'Y', 'Z', 'U1', 'U2', 'U3'])
        for row in results_data:
            writer.writerow(row)




    # 获取单元积分点的应力数据
    elements = instance.elements
    stress_ip_data = stress_field.getSubset(region=instance, position=INTEGRATION_POINT)

    from collections import defaultdict

    element_ip_dict = defaultdict(list)
    for value in stress_ip_data.values:
        element_ip_dict[value.elementLabel].append(value)

    # 遍历每个单元，提取其所有积分点的应力数据
    element_results = []

    for element in instance.elements:
        elem_label = element.label

        # 获取当前单元的所有积分点数据
        ip_values = element_ip_dict.get(elem_label, [])

        # 遍历该单元的所有积分点
        for ip_value in ip_values:
            s_data = ip_value.data
            ip_number = ip_value.integrationPoint

            s11 = s_data[0]
            s22 = s_data[1]
            s33 = s_data[2]
            s12 = s_data[3]
            s13 = s_data[4]
            s23 = s_data[5]

            element_results.append([
                elem_label, ip_number,
                s11, s22, s33,
                s12, s13, s23
            ])

    # 保存单元积分点数据到新的CSV文件
    with open(f'element_stress_{k}.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['Element', 'IntegrationPoint', 'S11', 'S22', 'S33', 'S12', 'S13', 'S23'])
        for row in element_results:
            writer.writerow(row)
        odb.close()

    # #####################  初始化，壁板回到原位置，清除加载量   #####################################################
    a = mdb.models['Model-1'].rootAssembly
    a.translate(instanceList=('Part-2-1',), vector=(x1, 0.0, y1))
    del mdb.models['Model-1'].loads['Load-1']
    print(f'clear out 第{k}次')

print('done')
