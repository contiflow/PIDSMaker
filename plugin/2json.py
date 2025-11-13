import json

# 定义要识别的Actions集合
actions_set = {
    "CREATE", "DELETE", "MODIFY", "READ", "RENAME", "WRITE",
    "MESSAGE", "OPEN", "START", "LOAD", "TERMINATE", "ADD",
    "EDIT", "REMOVE", "COMMAND", "REMOTE_CREATE", "GRANT",
    "INTERACTIVE", "LOGIN", "LOGOUT", "RDP", "REMOTE", "UNLOCK"
}

data = []
seen_entries = set()  # 用于跟踪已处理的条目，防止重复

with open('./origin/less-output-AIA-51-75.ecar-last-new.txt', 'r') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
            
        parts = line.split()
        event = None
        subject_part = []
        object_part = []
        in_subject = True
        
        for part in parts:
            if part in actions_set and in_subject:
                event = part
                in_subject = False
            elif event:
                object_part.append(part)
            else:
                subject_part.append(part)
                
        subject = " ".join(subject_part)
        obj = " ".join(object_part)
        
        # 创建唯一标识用于检测重复
        entry_identifier = (subject, event, obj)
        
        # 只添加未出现过的条目
        if entry_identifier not in seen_entries:
            seen_entries.add(entry_identifier)
            data.append({
                "subject": subject,
                "event": event,
                "object": obj
            })

with open('./outjson/output-51-75.jsonl', 'w') as f:
    for item in data:
        f.write(json.dumps(item) + '\n')
