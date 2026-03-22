
try:
    import nodes
    print("导入成功！节点数量:", len(nodes.NODE_CLASS_MAPPINGS))
    print("节点名称:", list(nodes.NODE_CLASS_MAPPINGS.keys()))
except Exception as e:
    print("导入失败，错误信息:")
    import traceback
    traceback.print_exc()
