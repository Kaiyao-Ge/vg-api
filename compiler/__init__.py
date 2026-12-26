"""VG frontend, typed IR and code generation."""
import sys

# The passes recurse over the source, and the default is too little for the NESTING of the parser.
# An expression with many operators can still be too long, see limited.
sys.setrecursionlimit(max(5000, sys.getrecursionlimit()))
