from pathlib import Path

p = Path("SVDLLM_memdiag.py")
s = p.read_text()

helper = '''

# ================= MEMORY DIAGNOSTICS =================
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
    print("\\\\n========== CUDA MEMORY DIAGNOSTIC ==========", flush=True)
    print("Time:", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    print("Event:", event, flush=True)
    print("Stage:", _DIAG["stage"], flush=True)
    print("Layer:", _DIAG["layer"], flush=True)
    print("Linear:", _DIAG["linear"], flush=True)
    print("Operation:", _DIAG["operation"], flush=True)

    if torch.cuda.is_available():
        try:
            dev = torch.device("cuda")
            allocated = torch.cuda.memory_allocated(dev) / 1024**3
            reserved = torch.cuda.memory_reserved(dev) / 1024**3
            peak = torch.cuda.max_memory_allocated(dev) / 1024**3
            free, total = torch.cuda.mem_get_info(dev)

            print(f"Allocated: {allocated:.2f} GiB", flush=True)
            print(f"Reserved:  {reserved:.2f} GiB", flush=True)
            print(f"Peak:      {peak:.2f} GiB", flush=True)
            print(f"Free:      {free / 1024**3:.2f} GiB", flush=True)
            print(f"Total:     {total / 1024**3:.2f} GiB", flush=True)
        except Exception as e:
            print("Memory query failed:", repr(e), flush=True)

    print("============================================\\\\n", flush=True)

def _diag_excepthook(exc_type, exc_value, exc_tb):
    _diag_report("UNHANDLED EXCEPTION")
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.__excepthook__(exc_type, exc_value, exc_tb)

sys.excepthook = _diag_excepthook
# ======================================================
'''

replacements = [
    (
        'current_path = os.path.dirname(os.path.abspath(__file__))',
        helper + '\\ncurrent_path = os.path.dirname(os.path.abspath(__file__))'
    ),
    (
        '    for i in tqdm(range(len(layers))):\\n        layer_profile = {}\\n        layer = layers[i].to(dev)',
        '''    for i in tqdm(range(len(layers))):
        _diag_set("Whitening statistics", i, None, "Move layer to GPU")
        _diag_report("Before layer profiling")
        layer_profile = {}
        layer = layers[i].to(dev)'''
    ),
    (
        '        handles = []\\n        for name in subset:\\n            subset[name].scaling_diag_matrix = 0\\n            handles.append(subset[name].register_forward_hook(hook))',
        '''        handles = []
        for name in subset:
            subset[name].scaling_diag_matrix = 0

            def _linear_pre_hook(module, inputs, _name=name, _layer=i):
                _diag_set("Whitening statistics", _layer, _name, "Linear forward")

            handles.append(subset[name].register_forward_pre_hook(_linear_pre_hook))
            handles.append(subset[name].register_forward_hook(hook))'''
    ),
    (
        '        for name in subset:\\n            raw_scaling_diag_matrix = subset[name].scaling_diag_matrix.double().to(dev)\\n            try:\\n                scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix)',
        '''        for name in subset:
            _diag_set("Whitening statistics", i, name, "Cholesky input transfer")
            raw_scaling_diag_matrix = subset[name].scaling_diag_matrix.double().to(dev)
            try:
                _diag_set("Whitening statistics", i, name, "torch.linalg.cholesky")
                scaling_diag_matrix = torch.linalg.cholesky(raw_scaling_diag_matrix)'''
    ),
    (
        '    for i in tqdm(range(len(layers))):\\n        layer = layers[i]\\n        subset = find_layers(layer)',
        '''    for i in tqdm(range(len(layers))):
        _diag_set("Whitening SVD", i, None, "Prepare layer")
        _diag_report("Before SVD layer")
        layer = layers[i]
        subset = find_layers(layer)'''
    ),
    (
        '        for name in subset:\\n            W = subset[name].weight.data.float().to(dev)\\n            dtype = W.dtype',
        '''        for name in subset:
            _diag_set("Whitening SVD", i, name, "Convert weight to FP32 and GPU")
            W = subset[name].weight.data.float().to(dev)
            dtype = W.dtype'''
    ),
    (
        '            try:\\n                scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)',
        '''            try:
                _diag_set("Whitening SVD", i, name, "torch.linalg.inv")
                scaling_matrix_inv = torch.linalg.inv(scaling_diag_matrix)'''
    ),
    (
        '            W_scale = torch.matmul(W, scaling_diag_matrix)\\n            U, S, VT = torch.linalg.svd(W_scale, full_matrices=False)',
        '''            _diag_set("Whitening SVD", i, name, "torch.matmul W_scale")
            W_scale = torch.matmul(W, scaling_diag_matrix)
            _diag_report("After W_scale construction")

            _diag_set("Whitening SVD", i, name, "torch.linalg.svd")
            _diag_report("Before torch.linalg.svd")
            U, S, VT = torch.linalg.svd(W_scale, full_matrices=False)
            _diag_report("After torch.linalg.svd")'''
    ),
]

for old, new in replacements:
    count = s.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one match, found {count}:\\n{old[:180]}"
        )
    s = s.replace(old, new, 1)

p.write_text(s)
print("Diagnostic instrumentation installed.")
