from pathlib import Path

p = Path("SVDLLM_memdiag.py")
original = p.read_text()

if "# MEMDIAG_V2_INSTALLED" in original:
    raise SystemExit("ERROR: V2 instrumentation already exists.")

s = original

helper = '''
# MEMDIAG_V2_INSTALLED
import traceback
import time

_DIAG = {
    "stage": "Initialization",
    "layer": None,
    "linear": None,
    "operation": None,
}

def _diag_set(stage, layer=None, linear=None, operation=None):
    _DIAG.update({
        "stage": stage,
        "layer": layer,
        "linear": linear,
        "operation": operation,
    })

def _diag_report(event):
    print("\\\\n========== MEMDIAG ==========", flush=True)
    print("Time:", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    print("Event:", event, flush=True)
    for key, value in _DIAG.items():
        print(f"{key}: {value}", flush=True)

    if torch.cuda.is_available():
        try:
            d = torch.device("cuda")
            free, total = torch.cuda.mem_get_info(d)
            print(f"allocated_GiB={torch.cuda.memory_allocated(d)/1024**3:.3f}", flush=True)
            print(f"reserved_GiB={torch.cuda.memory_reserved(d)/1024**3:.3f}", flush=True)
            print(f"peak_allocated_GiB={torch.cuda.max_memory_allocated(d)/1024**3:.3f}", flush=True)
            print(f"free_GiB={free/1024**3:.3f}", flush=True)
            print(f"total_GiB={total/1024**3:.3f}", flush=True)
        except Exception as e:
            print("Memory query failed:", repr(e), flush=True)
    print("==============================\\\\n", flush=True)

def _diag_excepthook(exc_type, exc_value, exc_tb):
    _diag_report("UNHANDLED EXCEPTION")
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.__excepthook__(exc_type, exc_value, exc_tb)

sys.excepthook = _diag_excepthook

'''

anchor = 'current_path = os.path.dirname(os.path.abspath(__file__))'
if s.count(anchor) != 1:
    raise SystemExit("Cannot uniquely locate import anchor.")
s = s.replace(anchor, helper + anchor, 1)

def replace_once(source, old, new, label):
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected 1 match, got {count}")
    return source.replace(old, new, 1)

# Low-resource statistics: uniquely identify the second function's body.
old = '''    for i in tqdm(range(len(layers))):
        layer_profile = {}
        layer = layers[i].to(dev)
        subset = find_layers(layer)        '''

new = '''    for i in tqdm(range(len(layers))):
        _diag_set("Whitening statistics", i, None, "Move layer to GPU")
        _diag_report("Before layer profiling")
        layer_profile = {}
        layer = layers[i].to(dev)
        subset = find_layers(layer)        '''

s = replace_once(s, old, new, "statistics layer loop")

old = '''        for name in subset:
            subset[name].scaling_diag_matrix = 0
            handles.append(subset[name].register_forward_hook(hook))'''

new = '''        for name in subset:
            subset[name].scaling_diag_matrix = 0

            def _diag_linear_pre_hook(module, inputs, _name=name, _layer=i):
                _diag_set("Whitening statistics", _layer, _name, "Linear forward")

            handles.append(subset[name].register_forward_pre_hook(_diag_linear_pre_hook))
            handles.append(subset[name].register_forward_hook(hook))'''

s = replace_once(s, old, new, "linear hooks")

old = '''        for j in range(inps.shape[0]):
            if "opt" not in model_name:'''

new = '''        for j in range(inps.shape[0]):
            _diag_set("Whitening statistics", i, None, f"Transformer layer forward, sample {j}")
            if "opt" not in model_name:'''

s = replace_once(s, old, new, "sample forward")

old = '''        for name in subset:
            raw_scaling_diag_matrix = subset[name].scaling_diag_matrix.double().to(dev)
            try:
                scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix)'''

new = '''        for name in subset:
            _diag_set("Whitening statistics", i, name, "Covariance transfer to GPU")
            raw_scaling_diag_matrix = subset[name].scaling_diag_matrix.double().to(dev)
            try:
                _diag_set("Whitening statistics", i, name, "torch.linalg.cholesky")
                scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix)'''

s = replace_once(s, old, new, "Cholesky")

# Whitening SVD: use function-scoped exact replacements.
start = s.index("def whitening(")
end = s.index("def whitening_local_update(", start)
prefix, body, suffix = s[:start], s[start:end], s[end:]

old = '''    for i in tqdm(range(len(layers))):
        layer = layers[i]
        subset = find_layers(layer)'''

new = '''    for i in tqdm(range(len(layers))):
        _diag_set("Whitening SVD", i, None, "Prepare layer")
        _diag_report("Before SVD layer")
        layer = layers[i]
        subset = find_layers(layer)'''

body = replace_once(body, old, new, "SVD layer loop")

old = '''        for name in subset:
            W = subset[name].weight.data.float().to(dev)
            dtype = W.dtype'''

new = '''        for name in subset:
            _diag_set("Whitening SVD", i, name, "Convert weight to FP32 and GPU")
            W = subset[name].weight.data.float().to(dev)
            dtype = W.dtype'''

body = replace_once(body, old, new, "SVD weight transfer")

old = '''            try:
                scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)'''

new = '''            try:
                _diag_set("Whitening SVD", i, name, "torch.linalg.inv")
                scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)'''

body = replace_once(body, old, new, "SVD inverse")

old = '''            W_scale = torch.matmul(W, scaling_diag_matrix)
            U, S, VT = torch.linalg.svd(W_scale, full_matrices=False)'''

new = '''            _diag_set("Whitening SVD", i, name, "torch.matmul W_scale")
            W_scale = torch.matmul(W, scaling_diag_matrix)
            _diag_report("After W_scale")

            _diag_set("Whitening SVD", i, name, "torch.linalg.svd")
            _diag_report("Before torch.linalg.svd")
            U, S, VT = torch.linalg.svd(W_scale, full_matrices=False)
            _diag_report("After torch.linalg.svd")'''

body = replace_once(body, old, new, "SVD operation")

s = prefix + body + suffix

# Only write after all exact-match checks have succeeded.
p.write_text(s)
print("V2 instrumentation installed.")
