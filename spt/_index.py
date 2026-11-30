def parse_index(value) -> int:
    key = str(value).strip()
    if '-' in key[1:]:
        key = key.replace('-', '')
    return int(key)
