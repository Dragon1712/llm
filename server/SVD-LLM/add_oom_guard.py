from pathlib import Path

p = Path("SVDLLM_memdiag.py")
s = p.read_text()

if "# MEMDIAG_OOM_GUARD" in s:
    raise SystemExit("OOM guard already installed.")

# Restrict modifications to the two relevant functions.
a = s.index("def profle_svdllm_low_resource(")
b = s.index("def whitening(", a)
stats = s[a:b]

old = '''            except Exception as e:
                print("Warning: eigen scaling_diag_matrix is not positive!")'''

new = '''            except torch.cuda.OutOfMemoryError:
                _diag_report("CUDA OOM during Cholesky")
                raise
            except Exception as e:
                print("Warning: eigen scaling_diag_matrix is not positive!")'''

if stats.count(old) != 1:
    raise SystemExit("Cholesky exception block did not match exactly.")

stats = stats.replace(old, new, 1)
s = s[:a] + stats + s[b:]

a = s.index("def whitening(")
b = s.index("def whitening_local_update(", a)
svd = s[a:b]

old = '''            except Exception as e:
                print("Warning: scaling_diag_matrix is not full rank!")'''

new = '''            except torch.cuda.OutOfMemoryError:
                _diag_report("CUDA OOM during matrix inverse")
                raise
            except Exception as e:
                print("Warning: scaling_diag_matrix is not full rank!")'''

if svd.count(old) != 1:
    raise SystemExit("Inverse exception block did not match exactly.")

svd = svd.replace(old, new, 1)
s = s[:a] + svd + s[b:]

s += "\\n# MEMDIAG_OOM_GUARD\\n"
p.write_text(s)

print("OOM guards installed.")
