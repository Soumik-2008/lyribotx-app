from uuid import uuid4


def new_id() -> str:
    return uuid4().hex


def serialize_doc(doc: dict | None):
    if not doc:
        return None

    result = {}
    for key, value in doc.items():
        if key == "_id":
            result["_id"] = str(value)
            result["id"] = str(value)
        else:
            result[key] = value

    return result


def serialize_list(docs: list[dict]):
    return [serialize_doc(doc) for doc in docs]
