# VG language specification

[中文](spec.zh-CN.md)

VG is experimental. The language rules may still change.

**The programmer describes values and how they change. The compiler decides how to store the data and execute the program.** The `cpu` and `gpu` qualifiers specify where computation takes place. The compiler and runtime decide where the data lives.

This specification defines the meaning of VG programs for people writing `.vg` files, implementing backends and writing tests. See [Installation](install.md) for build instructions and dependencies and [Command line](cli.md) for device options. Here, “must” states a testable requirement and “may” leaves the choice to the implementation. Syntax and numerical values outside the stated limits have no portability guarantees. Acceptance by one backend does not extend the specification.

- [1 Programs and observable behavior](#s1)
- [2 Source files, modules and syntax](#s2)
- [3 Types and values](#s3)
- [4 Evaluation order, functions and control flow](#s4)
- [5 Objects, lengths and lifetimes](#s5)
- [6 Parallel access and dependencies](#s6)
- [7 Streams, reductions and scans](#s7)
- [8 Graphics and frames](#s8)
- [9 Host modules and external functions](#s9)
- [10 Errors and diagnostics](#s10)
- [11 Implementation limits and verification](#s11)

<a id="s1"></a>
## 1 Programs and observable behavior

A program describes objects and computations that use them. The `cpu` qualifier marks control logic. The `gpu` qualifier marks a parallel entry point or a function used in that computation. Both can access the same array. The implementation decides which side holds a copy, whether to allocate a buffer and when to submit work.

```cpp
Array<int> a(4);
gpu void add(Array<int>& x, int k) {
    parallel for (int i : range(x.length())) { x[i] += k; }
}
cpu void main() {
    a[2] = 7;
    add(&a, 3);
    print(a[2]);
}
```

The program must print `10`. The declaration creates four elements initialized to zero. The CPU changes the third element to seven, each of four iterations adds three to its element, and the CPU reads the updated value. The runtime may defer submission or combine operations. The implementation handles uploads, downloads and waits.

### 1.1 Comparing executions

To compare two executions, use the same input bytes, sequence of calls, clock readings and events. Both targets must support the features the program uses. For executions within the defined domain, the following results must agree.

| Object or event | Requirement |
|---|---|
| Values | Scalars, fields, array elements actually read, live lengths and return values follow sections 3–7 |
| Objects | Assignment produces independent values. Changes to a borrowed parameter take effect on the argument |
| Order | Preserve branch choices, argument binding, dependencies and the order of prints, native calls, returns to the host and frame output |
| Failure | Reject statically invalid programs. During execution, report errors by the observation boundaries in section 10 and publish no results after a failure |

Memory addresses, storage policies, workgroups, thread IDs, buffer counts, queue waits, statistics logs and compilation time are not observable results of the language. Floating-point arithmetic and rasterization have their own comparison rules below. The requirements for equivalent successful executions exclude unordered races, operations outside the numerical domain, device loss and resource exhaustion.

### 1.2 Entry points and sessions

A standalone program normally has a single entry point, `cpu void main()`, called once per run. A program that draws a single frame can omit `main` and put parallel loops at the end of the file. The runner starts a frame and displays the last color image drawn. This form cannot also declare a regular CPU entry point. A C++ module selects entry points through its export list, independently of `main`. Modules cannot contain top-level loops.

A session initializes global values and objects once. Their state can persist across frames and module calls. Each new session starts from the initial state. Vulkan is the default backend. Selecting `native` explicitly runs parallel computations on the CPU. If the chosen target lacks a required feature, the build should fail without switching backends. A standalone program with no dispatches, images, meshes or draws always builds as `native` regardless of the selected target. GPU functions unreachable from `main` do not count toward this decision.

<a id="s2"></a>
## 2 Source files, modules and syntax

### 2.1 Lexical rules and names

- Source files use UTF-8 with an optional leading byte order mark (BOM). An encoding error produces `E0101` and identifies the file. Line endings may be LF, CRLF or a single CR. Line breaks and other whitespace can separate tokens.
- Outside comments and strings, only ASCII characters are allowed. This applies to names, digits and whitespace. Even an ideographic space produces `E0101`.
- A `//` comment runs to the end of the line. Block comments `/* … */` do not nest. An unterminated comment or string produces `E0101`.
- Import and mesh paths use double quotes with no escape processing. String literals in CPU expressions use JSON string escapes. They support Chinese characters, backslashes, double quotes, newlines and Unicode escapes. Unpaired surrogates, unescaped control characters and NUL are forbidden.
- Portable identifiers start with an ASCII letter or underscore, followed by letters, digits or underscores. Names are case-sensitive. Keywords are reserved. Compiler-generated names cannot clash with names in the program. A program may use the same function name as the standard library. Naming a function `print`, `clear`, `present`, `target`, `depthOnly`, `nextFrame`, `seconds`, `deltaTime` or the name of a numeric type produces `E0101`.
- An integer literal is a sequence of decimal digits without a sign. Negation uses unary `-`. A decimal point, an exponent or an `f` or `F` suffix makes a number floating-point, as in `0.5`, `.5`, `2e-3` and `2f`. There is no hexadecimal or implicit octal notation.
- Imports, written `import "path.vg";`, must come first in a file. Relative paths start in the directory of the file containing the import. Dependencies expand first, with each resolved path included only once. Cyclic imports, unreadable files, invalid UTF-8 and duplicate declarations produce `E0101`. The first three point to the `import`. VG automatically imports the standard library entry point [prelude.vg](../lib/prelude.vg).
- Top-level names share a scope throughout a compilation unit. Declare structs before use. VG collects function signatures first, so functions can refer to later definitions. Section 4 distinguishes functions with the same name. Parameters bind within the function. Block locals go out of scope at the end of the block. A local name cannot be redeclared while visible, and an iteration variable cannot shadow an existing variable. Portable programs should avoid recursive call cycles.
- Each statement, operand and `?:` counts as one level of nesting. Any of these with more than 200 enclosing levels produces `E0101` at that point. In `k = (1);` the `1` has two enclosing levels. In an `else if` chain, each `if` nests inside the preceding one. Count levels as follows.
  - An operand is the part between binary operators or the delimiters of `?:`. Examples include a number, a variable, a parenthesized expression, a call, `S{…}` or a unary operator with its operand. Thus `-x` has two levels.
  - A call, subscript or assignment target at the start of a statement belongs to the statement and adds no level of its own.
  - The update in a `for` loop belongs to the loop. The initializer is a separate statement.
  - The condition of `?:` lies outside the `?:`. Braces around a list add no level.
  - Counting starts at zero in each function body. Declarations outside functions do not count as statements.
- An expression with too many operators can also produce `E0101` regardless of nesting. Examples include a sum of thousands of terms and the expansion of a chain of hundreds of GPU function calls. The implementation sets the limit.

### 2.2 Grammar

The following EBNF covers common source forms. Quotes enclose literal tokens, `[]` marks an optional part, `{}` denotes repetition and `|` separates alternatives. Later sections give the type, scope and write restrictions for each stage.

```text
unit       = { import } { declaration } { parallel } ;
import     = "import" path ";" ;
declaration= record | global | mesh | function | external ;
external   = "extern" "cpu" (scalar | "void") id "(" [ nativeArg { "," nativeArg } ] ")" ";" ;
scalar     = "int" | "float" | "string" ;
nativeArg  = scalar id | ("in" | "out" | "inout") "Array" "<" ("int" | "float") [ rank ] ">" id ;
record     = "struct" id "{" field { field } "}" ";" ;
field      = (valueType | array | ( "Image" | "Images" ) "<" pixel ">" | "Depth") id ";" ;
array      = "Array" "<" element [ rank ] ">" ;
rank       = "," ("1" | "2" | "3") ;
numeric    = "int" | "float" | "vec2" | "vec3" | "vec4" ;
valueType  = numeric | recordName | "mat4" ;
resource   = array | "Mesh" "<" recordName ">"
           | ( "Image" | "Images" ) "<" pixel ">" | "Depth" ;
element    = numeric | "mat4" | recordName ;
type       = valueType | resource ;
global     = "const" valueType id "=" initializer ";"
           | [ "steady" ] globalVar ;
globalVar  = valueType id [ "=" initializer ] ";"
           | array id [ "(" exprs ")" | "=" initializer ] ";"
           | imageType id "(" [ sizeName "," ] expr ")" ";"
           | sized id "(" exprs ")" ";" ;
imageType  = "Image" "<" "vec4" ">" | "Depth" ;
sized      = ( "Image" | "Images" ) "<" pixel [ "," ( "f32" | "unorm8" | "srgb8" ) ] ">" | "Depth" ;
pixel      = "float" | "vec2" | "vec4" ;
sizeName   = "size" | "shadowSize" ;
mesh       = "Mesh" "<" recordName ">" id "="
             ( "load" "(" path ")" | "{" initializer { "," initializer } [","] "}" ) ";" ;
function   = ("cpu" | "gpu") result ( id | "operator" ("+" | "-" | "*" | "/") ) "(" [ param { "," param } ] ")" block ;
result     = type | "void" | "bool" | "auto" | "string" ;
param      = (type | "auto" | "string") [ "&" ] id ;
block      = "{" { statement } "}" ;
body       = block | statement ;
statement  = local ";" | update ";" | call ";" | "return" [ initializer ] ";"
           | "if" "(" expr ")" body [ "else" body ]
           | "while" "(" expr ")" body | ("break" | "continue") ";"
           | "for" "(" local ";" expr ";" update ")" body
           | parallel | "discard" ";" | id "." ( "emit" | "over" | "add" ) "(" [expr] ")" ";" ;
local      = [ "steady" ] localVar | "string" id "=" expr ;
localVar   = (type | "bool") id ( "=" initializer | "(" [ sizeName "," ] exprs ")" )
           | sized id "(" exprs ")" ;
update     = part "=" initializer | lvalue ("=" | "+=" | "-=" | "*=" | "/=" | "%=") initializer
           | ("++" | "--") lvalue ;
parallel   = "parallel" "for" "(" ( "int" id { "," "int" id } ":" "range" "(" exprs ")"
           | "auto" id ":" expr ) ")" body ;
initializer= expr | "{" initializer { "," initializer } "}" ;
expr       = primary | ("-" | "!" | "~") expr | expr binary expr | expr "?" expr ":" expr ;
primary    = number | stringLiteral | lvalue | call | "(" expr ")" | recordName "{" initializer { "," initializer } "}"
           | id { "." id } "." "length" "(" [ number ] ")" | id "." "vertices"
           | part [ "." ( "length" "(" [ number ] ")" | "levels" "(" ")" ) ]
           | primary "." id [ "[" exprs "]" | "." "length" "(" [ number ] ")" ] ;
lvalue     = id { "." id } { "[" exprs "]" } { "." id } ;
part       = id { "." id } { "[" exprs "]" | "." "level" "(" expr ")" } ;
exprs      = expr { "," expr } ;
call       = id "(" [ arguments ] ")" ;
arguments  = argument { "," argument } ;
argument   = initializer | "&" part ;
binary     = "*" | "/" | "%" | "+" | "-" | "<<" | ">>" | "<" | "<=" | ">" | ">=" | "==" | "!="
           | "&" | "^" | "|" | "&&" | "||" ;
```

Here `id` is an identifier, `recordName` a previously declared struct name, `path` a path literal and `number` a numeric literal. Forms such as `range` and `target` have special syntax resembling a call. The grammar alone does not allow every statement in a GPU entry point or every type as a global constant.

Precedence follows C. From highest to lowest the groups are parentheses, calls, subscripts and member access together, then unary `-`, `!` and `~`, multiplication, division and `%`, addition and subtraction, shifts, relational comparisons, equality comparisons, `&`, `^`, `|`, `&&`, `||` and the conditional expression. Binary operators associate to the left and conditional expressions to the right. An `else` binds to the nearest unmatched `if`. At the start of an argument, `&` denotes a borrow. Between two values it denotes bitwise AND. VG currently has no postfix increment and no compound assignments such as `<<=` or `&=`.

<a id="s3"></a>
## 3 Types and values

| Type | Meaning and range |
|---|---|
| `int` | Signed 32-bit integer from −2³¹ to 2³¹−1. The largest integer literal is 2147483647. Write the minimum value as `-2147483647 - 1` |
| `float` | Single-precision binary floating point. Stored values occupy 32 bits |
| `string` | A CPU local, parameter or return value. A string is a sequence of UTF-8 bytes without NUL, passed by value. It supports assignment, concatenation with `+` and `+=`, and bytewise comparison with `==` and `!=`. The byte count is `s.length()`. The read-only expression `s[i]` gives the value of byte `i` as an `int`, with `E0201` for an out-of-bounds access. VG performs no Unicode normalization. Strings cannot be globals, fields or array elements or appear in GPU code |
| `bool` | Result of comparisons, predicates and conditions. Literals are `true` and `false`. Allowed for locals and as the return type of CPU functions and GPU element functions. Disallowed for parameters, globals, fields and array elements |
| `vec2`, `vec3`, `vec4` | Vectors of 2, 3 or 4 `float` components. The expression `ivec2(...)` truncates components to integers. Its only use is conversion back to one of these vector types. It cannot appear in a constant expression |
| `mat4` | A 4×4 floating-point matrix of four `vec4` columns, aligned to 16 bytes. Allowed for locals, globals, fields, array elements and parameters of all kinds of functions |
| `struct S { … };` | A named value type with at least one field and unique field names. A flat record of numeric or `mat4` fields keeps its numeric layout. A record containing an earlier record, an array, `Image`, `Images` or `Depth` is a composite record (section 5.1) |
| `Array<T>`, `Array<T,2>`, `Array<T,3>` | A value comprising lengths and elements (section 5). The number of dimensions is part of the type. `Array<T,1>` is the same as `Array<T>` |
| `Image<T>` | A value comprising height, width and pixels of type `float`, `vec2` or `vec4` (section 5.4) |
| `Mesh<V>` | A value comprising vertices and optional indices. The same rules apply as for arrays (section 8) |
| `Depth` | A value comprising height, width and depth values. The pixel type is `float` (sections 5.4 and 8.1) |
| `void`, `auto` | The former indicates no return value. The latter denotes a type determined by the arguments or by the object being iterated over. VG has no general dynamic type |

### 3.1 Arithmetic and conversions

1. Addition, subtraction, multiplication and division of two integers produce an integer. Division truncates toward zero, so `-7/2` gives `-3`. Comparisons produce `bool`. Two `bool` values can be compared with `==` and `!=`. Mixed scalar arithmetic converts integers to floating point first. Conversion from `int` to `float` is implicit. The reverse requires `int(x)`. An integer can appear where a `float` is expected, as in `max(x,0)`. In the two result branches of a conditional expression, only integer literals convert implicitly, as in `x > 1 ? 1 : 0.5`. Use `float(n)` for an integer variable. Floating-point conversion to integer truncates toward zero. Explicit numeric conversions map false to 0 and true to 1.

   The integer operators `%`, `&`, `|`, `^`, `~`, `<<` and `>>` require `int` operands. The remainder has the sign of the dividend, so `-7 % 3` gives `-1`. Floating-point `mod` follows a different rule. Shift counts must be between 0 and 31. A left shift `<<` discards high bits shifted out. A right shift `>>` preserves the sign.
2. Portable integer computations must stay in range at every step, including every intermediate sum allowed in a reduction. A zero divisor, `INT_MIN / -1`, `INT_MIN % -1`, negating the minimum value, overflow and out-of-range conversions are outside the defined domain. The compiler rejects out-of-range integer literals. There is currently no general run-time trap for arithmetic errors. VG guarantees neither wraparound nor saturation nor identical overflow results across platforms. The reference interpreter stops the test case if a computation goes out of range.
3. Portable floating-point tests use finite values, finite intermediates and inputs within each function’s domain. Avoid relying on NaN payloads, bit patterns for signed zero, preservation of subnormal numbers or identical last bits for division and transcendental functions. Targets may fuse instructions and regroup reductions. Branches and filter thresholds that depend on approximate results need separate stability analysis. The comparison tolerances in section 11 apply only to the given samples.
4. Addition, subtraction, multiplication and division operate componentwise on vectors of the same width or a vector and a scalar. A single scalar constructor argument fills every component. Multiple arguments fill the components in order. Selections such as `v.xy` and `v.rgb` use one alphabet at a time, select 1 to 4 components and must refer to existing components. Assignment to several distinct components is allowed, as in `v.zx = vec2(1,2);`. Selections can be chained, so `v.zy.x` is `v.z`. Construct a `mat4` from four `vec4` columns. Read or write them as `m.x`, `m.y`, `m.z` and `m.w` in order, or select further components as in `m.w.xyz`. A `mat4` can multiply a `vec4` or another `mat4`.
5. Struct initialization follows declaration order. Both `S{a,b}` and, where the target type is known, `{a,b}` convert each field separately. Passing ordinary scalars, vectors and structs copies their values. Global values without an initializer start at zero throughout, as in `mat4 camera;`.

   Ordinary global data, literal meshes and the initial colors of global images require constant expressions.

   - A constant expression can contain literals, conversions, constructors, component and field access, operators, conditional expressions and function calls.
   - It can call `gpu` functions whose body is a single `return`, including library functions such as `radians(90)`. It can also call functions declared without bodies in [math.vg](../lib/math.vg), except for `smoothstep`, `reflect`, `transpose`, `inverse` and derivatives.
   - Each step gives a 32-bit result as at run time. An undefined or out-of-range step that actually executes produces `E0101`, as in `1/0` or `int(3e9)`.
   - Only the selected branch of a conditional expression is evaluated. Both branches must be constant expressions.

   A declaration such as `const int tile = 16;` names the value of a constant expression. It must appear outside functions and have an initializer. The allowed types are the same as for ordinary global data. The name stands for its value in every expression, including later constant expressions, and cannot be assigned to. The rank of an array and the `k` in `a.length(k)` still require numeric literals. Global array and image lengths are also constant expressions, as in `Array<float> a(4*tile);`.
6. A one-dimensional array can be a nonempty list of elements, as in `Array<int> a = {1,2,3};` or `Array<P> p = { {1,0.5}, {2,1} };`. Its length is the element count. Lists can initialize globals and CPU locals, appear in assignments and returns, and serve as arguments in CPU code, as in `total({1,2,3})`. In a global list, elements can call only GPU functions whose body is a single `return`.

<a id="s4"></a>
## 4 Evaluation order, functions and control flow

- The CPU executes statements in order. It evaluates arguments once each, from left to right. For a one-dimensional array in `f(a[i], change(&a))`, the first argument keeps the element value from before `change`. An element read evaluates the index first and reads the element afterward. This holds for array variables and record fields alike. Both `a[f(&a)]` and `s.d[f(&s.d)]` therefore read the element after `f` runs. Section 5.1 covers array and writable arguments.
- Both operands of `&&` and `||` must be `bool`. The operator `!` negates a `bool`. On the CPU and GPU, `&&` skips the right operand if the left is false, and `||` skips it if the left is true. Thus `i > 0 && a[i-1] > 0` does not read the array when `i` is 0. A skipped operand cannot call an external function or start a new frame.
- Conditions must be `bool`. A false `if` skips its body and runs the `else` body if present. The expression `cond ? yes : no` evaluates only the selected branch. Both results must have the same type.
- A `while` loop checks its condition before each iteration. A `for` loop initializes once, then repeats the test, body and update. A loop with zero iterations never enters the body. A `break` exits the innermost `for` or `while`. A `continue` proceeds to its next iteration, running the update first in a `for` loop.
- A `continue` directly in a `parallel for` ends the current iteration and preserves earlier writes. Directly in a fragment loop, use `discard` instead. A `continue` there produces `E0101`. Inner `for` and `while` loops in either kind of loop can use `continue`. Using `break` to exit a `parallel for` produces `E0101`.
- A function that returns a value must end with a return statement or an `if … else` whose branches both end in a return. A CPU function with no return value can exit early with `return;`.
- Ordinary assignment determines the target location first, then evaluates the right side and writes the result. In `a[next()] += f()`, VG evaluates the index once, reads the old value, evaluates the right side and rechecks the current live length at writeback. Assignment is a statement. Section 7 gives the special meaning of whole-array assignment in a GPU entry point.
- CPU code can call CPU functions, GPU entry points, functions returning whole-array results and GPU element functions that only compute values, as in `camera = perspective(...)`. Element functions run directly on the CPU without launching GPU work. Functions with image parameters or stream results cannot run this way. A `gpu void` entry point consists of parallel loops, whole-array operations, calls that can be expanded and temporary results of bounded size. Intermediate scalar results in an entry point can feed later computations. Global `int` and `float` variables can also be assigned scalar expressions, as in `total = at(a,0)+1;`. A GPU element function computes one value and can use local control flow. It cannot start a whole-array computation or call CPU code. Fragments cannot write ordinary arrays.
- Element functions can take array parameters and read their elements and lengths, as in `gpu Flow at(Array<Flow,2> u, float y, float x)`. Within GPU code, an array argument must name an array variable or field. A CPU caller can also pass a selected array (section 5.3). A GPU function returning a single value is a whole-array function if it contains a `parallel for`, assigns to a global or an entire array, passes an entire array to an operation such as `sum` or calls another whole-array function. Such a function can return only `int` or `float` and cannot be called inside a parallel loop body. Call counts do not determine dispatch counts. The compiler may split or combine computations or reuse results while preserving observable behavior. Classification depends only on the function and the functions selected by argument type within it, regardless of where it is called.
- In an element function, a scalar, vector, `mat4` or flat numeric record passed by value is a local variable initialized at the call. Assigning to it or one of its fields leaves the caller's value unchanged. Arrays and images remain subject to the borrowing rules in section 5.1. All iterations of a GPU entry point or whole-array function share its value parameters. To modify a value in a parallel loop, copy it to a local variable inside the loop.
- Functions in the same stage can share a name if their parameter types differ. The names of `extern` functions, `main` and exported entry points must be unique among program functions. Calls resolve as follows.
  - Try the program’s functions first. If none applies, try the standard library, then language built-ins such as `sample`, `cube` and `sum`.
  - Within a scope, prefer an exact argument type match, then a match requiring only `int` to `float` conversion, then a componentwise operation, then an `auto` function with the right number of arguments. A tie produces `E0101` listing both declarations.
  - Selection uses types alone, independently of the calling stage. Selecting a `cpu` function in GPU code produces `E0101` without falling back to a library function of the same name.
  - Resolve functions passed as arguments by the elements they receive.
  - Calls within the standard library look only in the library. Program functions of the same name cannot change library behavior.
- A `gpu` function whose parameters and result are all `float` also accepts vectors of equal width. It evaluates each component separately and returns a vector. Scalar `float` and `int` arguments apply to every component. Examples include `clamp(color,0,1)`, `mix(a,b,t)` and `pow(color,vec3(2.2))`. Each argument is evaluated once.
- A `gpu` function named `operator+`, `operator-`, `operator*` or `operator/` defines an operation on structs or `mat4`, as in `gpu Dual operator*(Dual a, Dual b) { … }`. It has two parameters, or one for unary `operator-`. At least one must be a struct or `mat4`. Apart from the operator syntax, it follows the ordinary function rules. Precedence stays the same. The operation `a *= b` means `a = a*b`.
- The compiler may expand a call to another whole-array function inside a GPU entry point. Scalar arguments keep their values at the time of the call despite later writes. Arrays and streams passed by value, as in `map(c,add,a[0])`, likewise keep their elements from the time of the call. If the callee overwrites a source before the last read, the compiler saves its previous value first. This is unavailable for multidimensional arrays, images and globals read directly by a function in a stream. Such cases produce `E0103`. Resource arguments must bind to existing objects. Expanded functions cannot be recursive.
- For each set of argument types, a `gpu auto` function generates an ordinary element function with the same rules as explicitly typed code. CPU code can call it too. The first `return` determines the result type and every other `return` must agree. Arguments retain their original types, including `int` for integer literals. Such functions cannot be recursive.
- A `gpu auto` function that returns a stream (`map`, `filter`, `sum` and similar operations) or reads `instance` expands at the call site. Its body must be a single `return`. A `gpu void` function with `auto` parameters also expands at the call site. Neither form permits recursion. Section 7 describes when stream arguments are evaluated.
- CPU code can allocate local storage. GPU code cannot allocate arrays dynamically per iteration. Temporary arrays for whole-array computations need a known capacity on entry to the function (section 5.2). Element computations can use local numeric values. The CPU function `print(x)` accepts a scalar or string and appends a newline on each call. It prints booleans as 0 or 1. Diagnostics and execution statistics are separate from program output.

<a id="s5"></a>
## 5 Objects, lengths and lifetimes

### 5.1 Array values and writable borrows

| Syntax | Object and initial state |
|---|---|
| `Array<int> a(64);` | A new array of 64 zeros with live length 64 |
| `Array<float> b(n);` | A CPU local. VG evaluates `n` once on reaching the declaration. It must be a positive `int` within the target’s resource limits |
| `Array<int> result;` | A global whole-array result with capacity inferred from its definitions. VG rejects it if it cannot prove a finite positive upper bound |
| `Array<int> b = a;` or `b = a;` | CPU declaration or reassignment. The length travels with the value. Subsequent writes to either array leave the other unchanged |
| `Array<int> b = selectItems(a);` | If `selectItems` is a GPU function returning a whole-array result, each call produces an independent observable result |
| `return a;` | The CPU returns the current array value. The caller can modify it independently |

Ordinary array parameters are read-only. A parameter written `Array<int>& dst` and a call written `f(&a)` borrow the variable for the duration of the call and permit changes to it. A writable position can be a variable, a field, an array selected by its leading coordinates (section 5.3) or an image part (section 5.4). A composite record in a CPU array can also be borrowed by index. Individual elements of ordinary numeric arrays and temporary values cannot be borrowed. A borrow itself cannot be stored or returned.

```cpp
struct State { Array<int> data; int count; };
cpu State make(int size) {
    Array<int> data(size);
    return State{data,0};
}
cpu State append(State& s, int x) {
    s.data[s.count]=x;
    ++s.count;
    return s;
}
cpu void main() {
    State a=make(2);
    State b=append(&a,7);
    a.data[0]=9;
    print(b.data[0]);  // 7
    print(b.count);    // 1
}
```

With `State s`, both scalar and array fields are read-only. With `State& s`, the function can modify fields or reassign the whole record. The statement `return s;` takes the current value, preserving each array’s live length. Later changes to the caller’s variable leave the return value unchanged. Construction, assignment and return evaluate all fields in declaration order before updating the destination. A factory call runs once. Its result can go directly to another function or be used for field access, as in `make(2).data.length()`.

A composite record can be a CPU local, parameter, return value or element of a one-dimensional array. A record containing no array of composite records can also be a parameter of a `gpu void` entry point. The entry sees the fields as ordinary parameters. Only writable resources can be modified there. The record has no device layout and cannot be a global, mesh vertex, GPU result or native ABI type. A composite can nest up to 32 levels and expand to 256 fields, counting each flat numeric record as one field.

**Arrays of composite records.** For a composite record `S`, CPU code can use `Array<S> a = {s,t};` or `Array<S> a(n,seed);`. The length must be positive. The seed expression runs once. Each element gets its own value. Elements have the same type but their array fields may have different shapes. The collection can itself be a CPU parameter, return value or record field. CPU code selects an element or field before passing it to a GPU entry under the usual rules.

`a[i]=s` replaces one element. Assigning `a[i].w=b` can change the shape of an array field. A matrix row `a[i].w[j]` still requires a matching length. After `old=a`, changes to either value leave the other intact. The call `f(&a[i],&a[j])` requires distinct indices. Borrowing an element overlaps borrowing one of its fields. Separate fields of the same element can be borrowed together.

For example, `Pair p=Pair{a[i],b[j]};` creates independent field values. Changing `p` through `update(&p)` leaves `a` and `b` intact. To modify the original rows, pass `&a[i]` and `&b[j]` separately. `&Pair{a[i],b[j]}` attempts to borrow a temporary and produces `E0103`.

An entry can forward a resource field to another GPU region. For example, `shift(p.right.data,&p.right.data)` follows the same snapshot rules as passing an array directly. During GPU region expansion, a composite record cannot overlap another record or resource argument if either is writable. Calls such as `step(p,&p)` and `step(p,&p.right.data)` then produce `E0103`. Calling the entry from CPU code allows the old value to be preserved.

1. VG evaluates each argument once, from left to right. A read-only selection is checked immediately, even if the callee ignores it. For a writable selection, VG remembers its position and evaluated coordinates. After the last argument, VG resolves the positions in parameter order against their current parents, checks each axis from outermost to innermost, checks for overlap and activates all writable borrows together. They end on return. In `add(&t, loss, mul(&t,x,y))`, the inner call finishes first and the outer call receives the updated `t`.
2. Both `f(a,&a)` and `f(&a,a)` are legal. A read-only parameter always observes the version passed to it. If an array, a selected part or a composite record goes first by value and evaluating a later argument might modify the same location, as in `value(t,add(&t,x,y))`, this version of VG rejects the call. Store the inner result in a local first. Scalars already read are exempt.
3. Two writable locations cannot coincide or contain one another. The call `step(&s.v,&s.p)` is legal. Both `f(&s,&s.v)` and `f(&a,&a)` are illegal. A writable parameter can be borrowed again by a nested call. When a global array or any part of it is borrowed for writing, the callee and its direct and indirect callees cannot also access it by its global name.
4. Native calls follow the direction and exclusivity rules in section 9.2. An `out` argument needs no previous contents. Static borrow errors produce `E0103`.

Independent values may temporarily share physical storage. Before a write the implementation must protect any version that remains observable. A complete overwrite can go directly into a new buffer. An in-place update is possible if the implementation proves that the old contents will never be read again. The backend may assume disjoint storage only when the bindings guarantee distinct address ranges.

Numeric values start at zero, including every field of a struct and every component of a vector. The implementation may skip physically zeroing bytes that are never observed before a guaranteed complete overwrite. Partial writes must preserve the other elements and fields. A fresh declaration in another call or loop iteration must never expose data left by a previous user of pooled storage.

Global resources persist for the session. Local variables live until the end of their scope. The implementation must keep a version available as long as the caller, a return value or outstanding device work still needs it. Its storage cannot be repurposed before the last read required by the language. VG provides no address comparisons, raw pointers, manual deallocation or way to force an allocation location.

### 5.2 Capacity and live length

Capacity `C` bounds how many elements an object can hold. Live length `N` counts how many exist now. The invariant is `0 ≤ N ≤ C`. Length belongs to the value. Arrays created by declarations and lists start with length equal to capacity. CPU assignment gives the destination both the source length and its capacity. Whole-array assignment preserves destination capacity and sets the length to that of the new result. After filtering, `N` can therefore be smaller than `C`. A declaration cannot specify zero length directly.

A declaration inside a GPU function starts afresh on each call with the declared length and a zero at every position. The length can depend on parameters, global scalars and array lengths, as in `Array<int> w(n*n);`. Using a value computed on the GPU produces `E0202`. Only the direct form `Array<T> w(f.length());` allows `f` to be a variable-length array. If `f` is empty, `w` is empty too.

Suppose `source` has fixed length 4. Each row describes a separate program. The declaration is global and the whole-array assignment occurs in a GPU entry point.

| Declaration | Definition | Before the first call | After the call |
|---|---|---|---|
| `Array<int> y;` | `y = map(source, id);` | Length 4, all zeros | Length 4 |
| `Array<int> y(8);` | `y = filter(source, keep);` | Length 8, all zeros | Number of elements passing the predicate, at most 4 |
| `Array<int> y;` | `y = scan(selected);` where `selected` is filtered from `source` | Length 4, all zeros | Input length at the time of the scan |

An array declared without a length takes the largest input capacity among its definitions.

- A temporary array in a GPU function takes the input capacity for each call. The CPU can therefore determine the input length at run time.
- A global array persists across calls and needs a capacity known at compile time. If an input can hold arrays of different lengths over time, the largest counts.

A temporary array in a GPU function whose length is a constant expression is allocated at most once, subject to the exception in section 5.3.

An array is variable-length if any of the following holds, regardless of whether the corresponding statement runs.

1. It receives the result of `filter` or a result derived from another variable-length array, as in `y = scan(selected);`. This includes results received through writable parameters.
2. It takes its declared length from a variable-length array.
3. Its declaration omits the length and it receives results of different lengths or also receives whole-array assignments in CPU code.

A variable-length array can receive results of different lengths in succession. Its capacity must cover each input. Whole-array assignment leaves the lengths of other arrays unchanged (section 7).

Insufficient capacity produces `E0202` on entry to the GPU function, before any write. The check uses the input upper bound regardless of how many elements survive. In a GPU function, `Array<T> w(f.length());` takes its length from the live length of `f` and its capacity from the capacity of `f`. A result exceeding that capacity still produces an error, even in a whole-array assignment immediately after the declaration.

- The expression `a.length()` returns `N` at the time of evaluation. Storing it in an integer captures that number. Only reevaluating the expression observes a subsequently published length. The length and elements always belong to the same version of the result.
- Indices start at 0 and must have type `int` with `0 ≤ i < N`. Negative indices, the length itself and indices in the unused capacity are out of bounds. Checks apply to reads, writes, field writes and writeback using a previously captured index.
- Whole-array assignment gives a variable-length array a new live length. It can grow, shrink or become empty. Saved values keep their old lengths. Indexing cannot reach a tail left over from an earlier operation. An ordinary write to a live element leaves the length unchanged.
- A program that queries only lengths may dispense with element storage. It must preserve the computations that determine lengths, all required checks and any previously captured values.
- A complete overwrite requires new values for every needed element and field on every path. Reads through known aliases, conditional writes, partial field updates or empty iterations can leave old contents observable. The implementation must preserve such contents.

### 5.3 Multidimensional arrays

```cpp
gpu void relax(Array<float,2>& p) {
    parallel for (int y, int x : range(p.length(0), p.length(1))) {
        float s = 0.0;
        if (x > 0) s += p[y,x-1];
        if (y > 0) s += p[y-1,x];
        p[y,x] = s*0.5;
    }
}
cpu void main() {
    Array<float,2> p(2048,1024);  // 2048 rows of 1024 elements each
    relax(&p);
}
```

The length of each dimension belongs to the value and travels with assignments, returns, fields and arguments. Calls need no separate width and height arguments. Value semantics, borrowing, parallel versions and write conflicts follow the one-dimensional rules.

- Index an element as `[y,x]` or `[z,y,x]`. The last dimension is contiguous in memory. GPU code requires a complete index. CPU code can fix one or more leading coordinates and use the remaining dimensions as an array.
- The expression `a.length(k)` gives the length of dimension `k`, an integer literal from 0 through the rank minus one. The expression `a.length()` gives the total number of elements.
- On creation, every dimension must be positive and the total count must fit in an `int` and within the target’s resource limits. Failure produces `E0202`. Lengths given by constant expressions are checked at compile time, with error `E0101`. Inside a function, a length that calls a function with a body, as in `t(half(8))`, is computed and checked at run time. Global multidimensional arrays require explicit lengths for every dimension. Variable-length results and temporary arrays inside GPU functions must be one-dimensional.
- **Bounds are checked separately for each dimension.** At width 4, `p[1,-1]` and `p[0,3]` compute the same address, but the former still produces `E0201`.
- Assignment between arrays of different rank is illegal. Assignment to a whole variable updates its shape along with the value. Previously saved values retain their own shapes.

**Selecting by prefix on the CPU.** For `Array<int,3> a(2,3,5);`, `a[i]` is an `Array<int,2>` of shape `[3,5]`. Both `a[i,j]` and `a[i][j]` are `Array<int>` values of length 5. Coordinates in the selected array start at zero. `Array<int> saved=a[i,j];` and `return a[i,j];` preserve that row independently of subsequent changes. A saved variable may take a new shape.

- A read of `a[i][f(&a),k]` checks and takes the value of `a[i]` before calling `f`. If `i` is invalid, `f` never runs. If `f` replaces `a`, the read still uses the original plane. A complete element index `a[i,f(&a),k]` evaluates all coordinates before reading the current array.
- `a[i]=b;` and `fill(&a[i]);` write only the selected part. In `a[next()]=rhs(&a);`, VG saves the coordinate once, evaluates the right side and then checks the coordinate and every dimension against the current array. Each assignment through a borrowed part, including a nested borrow, must preserve its shape or fail immediately with `E0202`.
- `f(&a[i],&a[j,k])` has overlapping writable arguments exactly when `i==j`. Literal overlap produces `E0103` at compile time. Otherwise VG compares the common coordinates at activation. After `b=a;`, `f(&a[i],&b[i])` borrows two independent positions. In `f(a[i],&a[i])`, the read-only input keeps its previous contents.
- A fixed part cannot be passed directly or indirectly as the destination of a variable-length publication such as `filter` (`E0103`). Use an independent result. Fixed destinations of `map` and `scan` follow the live-length checks in section 7. Filling a whole row never authorizes discarding other rows.

CPU functions can change the shape with `reshape(a,h,w)`, `reshape(a,d,h,w)` and `flatten(p)`. Each returns a new value preserving element order. The total count for `reshape` must equal the live length or the operation produces `E0202`. Reshaping a filter result therefore waits for the GPU. The temporary result cannot be borrowed directly with `&`.

### 5.4 Images

```cpp
gpu void blur(Image<vec4>& a) {
    parallel for (int y, int x : range(a.length(0), a.length(1)))
        if (x > 0) a[y,x] = (a[y,x-1] + a[y,x])*0.5;
}
cpu void main() {
    Image<vec4> a(480,640);  // 480 rows of 640 pixels each, initially zero
    blur(&a);
    Image<vec4> b = a;       // Share storage until a write to either image
    present(b);
}
```

An image is a two-dimensional value. Assignment, return, borrowing, parallel versions, bounds and write conflicts follow the rules for two-dimensional arrays. An image can be a composite field. It cannot be an array element or an argument to a native function or whole-array operation.

- Pixels default to 16-bit floating-point storage. A declaration can instead specify `f32`, `unorm8` or `srgb8`, as in `Image<vec4,unorm8> a(h,w);`. Only `vec4` supports `srgb8`.
- Computation always uses 32-bit floating point. Writes round to the storage format. For 16-bit floating point the device chooses one of the two neighboring representable values. For `unorm8` the value is first clamped to the range 0 to 1, then rounded to one of 256 levels spaced 1/255 apart.
- The format belongs to the image value. It is absent from the type and parameter declarations. Assignment updates it along with size and contents. The same holds for the four samples in section 8.1.
- A parallel loop writing an `srgb8` image produces `E0102`. Drawing can write it.
- The declaration `Depth z(h,w);` creates a 32-bit depth image initialized to 1. It too is a two-dimensional value. Loops can read `z[y,x]`. Only drawing can write it.
- The call `clear(a, value);` sets all pixels to the same value of the pixel type. It changes only `a`. Earlier copies are unaffected.
- CPU code can query lengths but cannot access pixels directly. To obtain pixels on the CPU, write them to an array in a GPU loop and read the array.
- A GPU element function can read pixels and lengths of an image parameter and sample it. A GPU entry point cannot create an image or assign an entire image.
- A dimension exceeding the device limit produces `E0202`.

**Sampling.** The call `sample(a,uv)` interpolates linearly among four adjacent pixels. The `vec2` argument `uv` gives horizontal and then vertical position, from `(0,0)` at the top left to `(1,1)` at the bottom right. Column `x` has its center at `(x+0.5)/a.length(1)`. Sampling beyond an edge returns the edge pixel. The call `tile(a,uv)` instead repeats the image in all directions. Both return the pixel type and are available in fragment code, vertex code and parallel loops. CPU code cannot use them.

- Fragments select a level from differences in `uv` between neighboring fragments. Inside a conditional branch the result is therefore indeterminate unless a level is given. Vertex code and loops use level 0. An optional final `float` selects a level explicitly. Fractional values interpolate between two levels, and out-of-range values select the nearest level.
- Sampling reads the version at loop entry. It cannot see writes by the current iteration.
- For depth images, `sample` takes the nearest pixel and returns a `float`. There is no `tile` for depth images. Read a pixel directly with `z[y,x]`.
- Interpolation precision depends on the device. Use `a[y,x]` for an exact pixel. Linear interpolation of `f32` images is an optional Vulkan capability.

**Levels.** The CPU function `mipmaps(a)` returns the same image with all smaller levels. Each level halves the side lengths and averages pixels from the preceding level. The device determines the averaging method for odd side lengths. Levels belong to the value. The count `a.levels()` is 1 when there are no smaller levels. After a write to the whole image or one of its layers, the new value has only level 0. Values saved before the write are unchanged.

**Layers.** The declaration `Images<vec4> m(n,h,w);` creates `n` images of identical size and format. The format syntax is the same as for `Image`. Global declarations require all three lengths. The entire object is a value subject to the same rules as `Image`.

- GPU code can use `sample(m[i],uv)`, `m[i][y,x]` and `m[i].length(k)`. Each fragment can have a different `i`. An out-of-range index produces `E0201`. The layer count is `m.length(0)`.
- The call `mipmaps(m)` computes levels separately for each layer.
- The library function `copy` stores a depth image as one layer. The function `volume` samples layers as slices of a volume (section 8.2).

**Parts of an image.** In CPU code a layer `m[i]`, a level `a.level(k)` or their combination `m[i].level(k)` can appear wherever an image variable can, including as an `&` argument or on the left of an assignment. A function receives an ordinary `Image`. Loops, `clear` and drawing work unchanged.

```cpp
cpu void smaller(Image<vec4>& a) {
    a = mipmaps(a);  // Get all levels first, then rewrite them one by one
    for (int k = 1; k < a.levels(); ++k) shrink(a.level(k-1), &a.level(k));
}
```

- A side at level `k` has the corresponding level 0 length divided by 2 to the power `k`, truncated toward zero and clamped to at least 1. An out-of-range layer or level produces `E0201`. The expression `m.level(k)` selects level `k` of all layers and still has type `Images`.
- The declaration `Image<float> b = m[i];` copies that part. The assignment `m[i] = a;` writes that part, converting pixels to the format of `m`. A size mismatch produces `E0202`. This assignment also lets a program store a loop’s output as `srgb8`. In an image created with a color, only level 0 has four samples. Assigning an image without four samples to that level produces `E0102`.
- Writing `a.level(k)` leaves other levels unchanged. For levels in a new image, use `a = mipmaps(a);` as well. A uniform image needs no computation.
- A single call can read one part and write another without copying. For overlapping parts, a read-only parameter keeps the contents from the time of the call. Two parts of the same image can both be `&` arguments, for instance when a draw writes two layers. Overlap then produces `E0103`. The compiler reports it if both indices are literals. Otherwise VG compares them at call time.
- **Change in check order.** Passing `m[i]` by value checks the selection at the same point as saving it in a local. If `i` is invalid, `read(m[i],tick())` fails before `tick()` runs. Earlier versions could run `tick()` first. To require that effect first, evaluate it in a preceding statement. In `write(&m[i],tick())`, the selection is still checked after `tick()` (section 5.1).
- GPU code can sample or read pixels as described above. It cannot pass `m[i]` to a function.

**Cube maps.** The call `cube(m,dir)` treats six layers of `Images` as the six faces of a cube and samples along the `vec3` direction `dir`. The direction must be nonzero and need not be normalized. Sampling interpolates linearly between pixels and blends across edges with the neighboring face. Level selection follows `sample`. Use `cube(m,dir,level)` to specify a level.

For a pixel on a face, let `s=2*(x+0.5)/n-1` and `t=2*(y+0.5)/n-1`, where `x` is the column, `y` the row and `n` the side length. Each layer has the following face and pixel direction.

| Layer | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Face | +X | −X | +Y | −Y | +Z | −Z |
| Direction | `(1,-t,-s)` | `(-1,-t,s)` | `(s,1,t)` | `(s,-1,-t)` | `(s,-t,1)` | `(-s,-t,-1)` |

The value `m` must consist of six square images. VG checks this before starting the loop or draw, even if execution never reaches `cube`, and reports `E0202` on failure. A single loop can use `cube(m,dir)`, `sample(m[i],uv)` and `m[i][y,x]` together.

<a id="steady"></a>
### 5.5 Reusing a return value with `steady`

A global or CPU local variable can have the modifier `steady`. The ordinary rules for its type, scope, initialization and capacity still apply. Supported results include numeric values, local booleans, arrays, images, depth buffers and records of supported values. Strings, meshes and collections of composite records are excluded. Using the modifier on a constant, field, parameter, return type or GPU local produces `E0101`. Assigning the value to another variable leaves the other variable's declaration unchanged.

For a direct call `x = f(...)` in CPU code, including initialization, VG may keep the value already in `x` and skip the entire call. The destination must be the whole marked variable. Assigning a field or passing `&x` does not request reuse. The return value must be the function's only external result. A function may update private temporaries. Writable parameters, global writes, printing, presentation, time queries, external calls and unknown effects prevent reuse.

VG issues one `W0101` warning at the declared variable's name if any of these conditions holds. Compilation continues.

- No direct call assigns its return value to the whole variable.
- Every such call has effects that prevent reuse or that VG cannot classify.
- Only a local variable's initializer qualifies. Each execution of the declaration starts with an empty history.

One eligible assignment after initialization rules out this warning, even if other calls must run.

Argument evaluation and checks still run in order, including `g()` in `x = f(g())`. Each live destination remembers only the last result. Reuse requires the same function, argument values, globals the function or its callees may read, and the result still in the destination. Numeric comparisons use the bits of each component. Resources must match in logical version and selected view. If VG cannot establish a match, it runs the call. Earlier queued errors must still be reported.

Leaving scope or recovering a session clears the history. A C++ `span` counts as a fresh input on each entry. A session-owned array can match while its version remains unchanged.

Run with `VG_PROFILE=1` to see, for each marked variable, how often the result was reused, how often the function ran, and why each of those runs was needed. [Reusing the last result](performance.md#steady) has a worked example and explains the counters.

<a id="s6"></a>
## 6 Parallel access and dependencies

### 6.1 Iteration domains

A `parallel for (int i : range(n))` determines the iteration count on entry. The count `n` can be any integer expression such as `a.length()-1` or `2*k`, evaluated once before the loop. The iteration domain is `[0,n)`. Negative counts and counts above the target’s dispatch limit must be rejected. A count of `n == 0` is legal and skips the body. The iteration variable is read-only within the body.

A `parallel for (int y, int x : range(h,w))` runs once per pair `(y,x)` for a total of `h*w` iterations. A loop can have up to three variables. The number of variables must equal the number of lengths.

VG checks for negative lengths first. Any negative dimension produces `E0202`. It then checks for zero. A zero in any dimension skips the body. Finally it checks the product. Thus `range(0,-1)` fails and `range(0,7)` is legal.

For a multidimensional loop the CPU must be able to obtain each length before dispatch. Lengths can be computed from parameters, lengths and literals using arithmetic and conditional expressions, as in `int h = j > 3 ? 2 : 1;`. A length derived from an array element, a length still on the GPU or an element function result produces `E0102` on `vulkan`.

Statements within an iteration follow program order. Different iterations have no guaranteed order. Data dependencies determine the observable order between a complete parallel loop and subsequent computations. Earlier writes must be visible to later reads. Later writes must preserve old values still needed by reads. Independent computations may overlap. Loop fusion must preserve ordering, live lengths and error boundaries.

### 6.2 Parallel versions and write conflicts

Each iteration starts with the array version at loop entry and sees its own writes in source order. It cannot see writes by other iterations. At loop exit VG merges the changes from all iterations, preserving unwritten elements and fields. The condition and body of an inner sequential loop also see earlier writes by the current parallel iteration, including updates from the preceding inner iteration. Reading the same array through a helper after writing it currently requires a short function consisting of local variable definitions and one return statement. Other cases produce `E0103`. Pass the element value directly to a more complex helper.

Two different iterations writing the same element of the same array produce `E0203`, even if they write different fields or identical values. Compound assignment still performs a read, a computation and a write. Repeated keys in `bins[key[i]] += 1` must produce an error. There is no implicit reduction. For accumulation by key, use `scatterAdd` in section 7.

| Loop body or call | Conditions and effect |
|---|---|
| `a[i] += 1;` | Legal. Each iteration reads and writes its own element |
| `dst[i] = src[i] + 1;` | Legal within bounds, even when both arguments are the same array |
| `if (i>0) a[i] = a[i-1]+1;` | Preserves element 0. Every other element reads its left neighbor at loop entry. There is no sequential recurrence |
| `if (i < 1) a[0] = i;` | Legal. At most one write occurs |
| `a[0] = i;` | A conflict with two or more iterations. Even writing identical values would be illegal |
| `if (i < dst.length()) dst[i] = src[i];` | Only accesses in iterations taking the branch must be valid. The destination can be shorter than the iteration domain |

Writes proven disjoint need no conflict check. Two iterations address the same element only when their indices match in every dimension. The compiler reasons about this using the ranges of iteration variables and inner loop counters. Values common to all iterations can be unknown, including parameters, lengths and elements of arrays the loop leaves unchanged. Examples of writes the compiler can prove disjoint include the following.

- `c[y,x]`
- Two columns at a time, `c[y,2*x]` and `c[y,2*x+1]`
- A diagonal, `t[i,d-i]`
- `a[y*w+x]` in `range(h,w)`
- `a[i*width+j]` inside `for (int j=0; j<width; ++j)`

Even a single indirect write such as `a[k[i]]` needs a check for other iterations writing the same element. This applies to `+=` as well.

If reads also avoid elements written by other iterations, the update can run in place, as in `t[d,i] = t[d-1,i]`. An iteration that only reads back elements it wrote itself can also run in place. Reads of elements that other iterations might modify require the values at loop entry to be preserved.

The compiler first removes bounds checks it can prove unnecessary. It uses loop ranges, enclosing `if` and `else` branches, left operands of `&&` and `||`, conditional expressions and inner sequential loops. Examples include `if (x > 0) s += p[y,x-1];`, `p[y, x > 0 ? x-1 : 0]` and `for (int x=1; x<p.length(1); ++x) s += p[y,x-1];`.

For multidimensional arrays, if comparisons before dispatch can replace remaining checks, Vulkan keeps an additional shader without those checks. Before dispatch, VG compares dimension lengths and integer arguments. It uses the additional shader only if all conditions hold. Otherwise it uses the checked shader. The comparisons themselves never report errors. Other unproven indices, such as indices read from arrays, always receive individual checks. The `--dump-plan` option lists the conditions. The `--reference` option uses only the checked version and retains even checks that could be proven unnecessary.

The implementation may reject provably out-of-bounds accesses and conflicts in advance. It must check remaining writes for the iterations that actually participate, including indirect indices and conditional writes. Errors must be reported by the observation boundaries in section 10. The implementation cannot resolve a conflict by picking an arbitrary writer or turning the loop into a sequential recurrence.

### 6.3 Reads, writes and scheduling

The implementation needs to distinguish read-only access, write-only access, read-write access, length queries and writes that publish a new length. Reads depend on prior writes. Writes depend on prior reads and writes that still need to finish. Querying a fixed length does not read the elements. When omitting writeback of a read-only external parameter, the implementation must preserve any changes made through aliases.

Binding, elimination of temporary results, copying on demand, combining transfers and deferring synchronization must all follow these rules. In particular, an integer passed from one GPU computation to another may stay on the device. If the integer represents an earlier value, the implementation must capture that version before overwriting it. The CPU needs to retrieve the value only when it uses it for arithmetic, branching or printing.

<a id="s7"></a>
## 7 Streams, reductions and scans

A stream is an ordered sequence of elements. In the definitions below, `x[0] … x[N-1]` denotes the current live prefix of the input. Projection functions and predicates must be able to run as GPU element functions. A stream can be nested directly in whole-array expressions that support it or assigned to a named destination.

| Form | Result | Empty input |
|---|---|---|
| `map(a, f, k)` | Element `i` is `f(a[i], k)`. Length stays `N` | Length 0 |
| `map(a, b, f)` | Computes `f(a[i], b[i])` element by element. Both live lengths must match | Length 0 when both are empty |
| `filter(a, p, k)` | Keeps inputs satisfying `p(a[i], k)` in increasing order of original index, preserving the element type | Length 0 |
| `scan(a)` | Inclusive prefix sums. Element `i` sums elements 0 through `i` | Length 0 |
| `sum(a)` | Scalar sum of all live elements | Zero of the same type |
| `min(a)` | Smallest element | Requires a fixed positive length. Variable-length inputs are rejected |
| `max(a)` | Largest element | Requires a fixed positive length. Variable-length inputs are rejected |
| `dot(a,b)` | Sum of pairwise products of two numeric sequences of equal length | Two empty streams give 0 |
| `exclusive(a,&b)` | Library function for exclusive integer prefix sums. It sets `b[0]` to 0 and `b[i]` to the sum of elements 0 through `i-1` of `a`. It writes only the first `a.length()` elements. The destination `b` must have at least that many | No writes |
| `scatterAdd(k,v,&b)` | Library function for integer accumulation by key. Performs `b[k[i]] += v[i]` for each `i` and combines repeated keys. The value `v` can also be a single integer | Leaves `b` unchanged |

The operation `map` preserves the input shape. A two-input `map` and a `dot` require equal lengths in every dimension. Arrays of shapes `2×6` and `3×4` cannot be paired. `sum`, `min` and `max` accept any rank. The operations `filter` and `scan` accept only one dimension.

In `map`, all sequence arguments precede the function name and captured value arguments follow it. The arguments of `filter` are an array, a predicate returning `bool` and optional value arguments. Inside a GPU entry point the input and output of a filter cannot be the same variable. An input parameter passed by value is independent of a writable parameter, so a CPU call `pick(b,&b)` is legal. Elementwise updates and scans can reuse the input object in place. They should give the same result as computing from the original input before writing. In a GPU entry point, `dst = src;` between arrays of the same type assigns elements using the identity map. Section 5.1 covers CPU array assignment.

A variable-length destination (section 5.2) of `map` or `scan` takes the input length and needs enough capacity for the input upper bound. Other destinations must have exactly the input length. Even a longer destination produces `E0202`. The actual lengths at the time of the operation count. VG compares the live lengths of all inputs when the computation runs. Unequal lengths produce `E0202`, including an empty input paired with a nonempty one. The implementation cannot truncate to the shortest length.

`sum`, `min`, `max` and `scan` take scalar `int` or `float` elements. The one-argument forms `min(a)` and `max(a)` reduce an array or the result of `map`. The array implementation of `dot` comes from [streams.vg](../lib/streams.vg) and is distinct from the vector dot product. Compare integers exactly within the domain in section 3. Parallel sums and scans may regroup additions while preserving the elements belonging to each prefix.

Use `scatterAdd` as a separate statement in a GPU entry point. Array arguments must be one-dimensional integer arrays. Both `k` and `v` can also be a `map` over one array. Inputs take their values from before the call, so `k` and `v` can be `b` itself. Each bin’s old value counts once. Untouched bins keep their contents. A key outside the live range of `b` produces `E0201`. Unequal lengths of `k` and `v` produce `E0202`. Intermediate sums must also fit in an `int`. This example counts occurrences of each key.

```c
gpu void histogram(Array<int> keys, Array<int>& bins) {
    parallel for (int i : range(bins.length())) bins[i] = 0;
    scatterAdd(keys, 1, &bins);
}
```

For a stream example, start with `[3,1,4,2]`. Keeping values greater than 2 gives `[3,4]`, doubling gives `[6,8]` and scanning gives `[6,14]`. The two mapped values sum to `14`. If the next call filters out every element, both the map and scan must become empty and the sum must become zero. The old `14` must no longer be visible.

Streams are evaluated only as far as their consumers require. An unused stream performs no computation and reports no errors. For instance, a `map` with two inputs of different lengths can be passed to a parameter the function never uses. Values captured by `map` and `filter` are evaluated with the elements, using the values at call time. With no elements there is no evaluation. If `b` is empty, `map(b,add,b[1])` gives an empty result without error. Scalar arguments to a `gpu auto` function returning a stream are also part of that stream. Named destinations and local arrays always require evaluation.

When a whole-array call returns a fresh object, the caller can keep it beyond the next call. Assignment to a named destination updates that object. Fusion of `filter → map`, `map → sum` or several ordinary parallel traversals must preserve other consumers, previously captured scalars, required errors and observable intermediate results. Eliminating a write must never discard an expression with side effects.

<a id="s8"></a>
## 8 Graphics and frames

### 8.1 Meshes, images and drawing

Vulkan currently provides graphics support. In `Mesh<V>`, `V` must be a vertex struct. In a mesh without indices, each group of three vertices forms a triangle. A literal mesh must be nonempty and have a multiple of three vertices. The call `load("file.bin")` reads vertices in the target layout without a file header. The byte count must be a positive multiple of the size of one complete triangle. Relative paths in an imported module start in the directory of the declaring file.

- CPU code can create a mesh with `mesh(vertices)` or `mesh(vertices, indices)`. The arguments are `Array<V>` and `Array<int>` and their lengths can be determined at run time. When indices are present, each group of three indices forms a triangle. An empty vertex array produces `E0202`, as does an index count (vertex count for a nonindexed mesh) that is not a multiple of three. An out-of-bounds index produces `E0201` with its position. VG checks indices once at construction. If the GPU computed the indices, this check waits for the GPU.
- A mesh is a value. It can be a CPU local, a parameter or a return value and supports whole-object assignment. Assignment and argument passing defer copying vertices until one side changes them. Changes to the original arrays after construction leave the mesh unchanged. Parameters default to read-only. Modifying vertices requires `&` on both parameter and argument, or VG reports `E0103`.
- The loop `parallel for (auto v : mesh.vertices)` runs independently for each vertex, once per vertex regardless of indices. The vertex variable is writable. The expression `map(mesh.vertices, project)` produces a stream of clip-space positions. Positions and attributes must come from the same mesh.
- The declaration `Image<vec4> color(vec4(0));` creates a fixed-size color image, `Depth z(1);` creates a camera depth image and `Depth shadow(shadowSize,1);` creates a shadow depth image. The value arguments give initial values. The regular size can also be written `size`. If a variable or constant already uses either size name, that name denotes the variable or constant. Drawing preserves earlier image contents until a clear or overwrite.
- The expression `target(color,z)` binds color and camera depth. The expression `depthOnly(shadow)` binds shadow depth. Images must be declared first. An unknown name produces `E0101`. A draw cannot sample its own attachments. To read the contents from before the draw, also pass the image to a read-only parameter. A length query does not count as a read.
- Use `target(a,b,z)` to draw into one or more images created with either a color or dimensions. An optional `Depth` comes last. The viewport has the image size and all images must have the same dimensions, or VG reports `E0202`. Drawing changes only covered pixels. The form `target(a)` uses no depth. The form `target(a,in z)` compares depth without writing it, and `z` remains readable. The form `target(z)` writes only depth and is equivalent to `depthOnly(z)`.
- Drawing into or clearing an image parameter requires `&` on both parameter and argument. Omitting it produces `E0103`. When the same image is passed as a read-only argument and an `&` argument, the read-only parameter keeps the contents from the time of the call.
- The form `target(smooth(a),z)` uses four samples per pixel. At the end of drawing, VG writes their average into `a` and uses the first sample for depth. The image `a` must have been created with dimensions, or VG reports `E0102`. Images created with a color already have four samples. For multiple color images mark all of them `smooth`. Samples do not persist to the next draw. If `a` was not just cleared, all samples start from the current pixels of `a` and `z`, preserving pixels written by loops. Consecutive draws with identical targets share one set of samples.
- In [graphics.vg](../lib/graphics.vg), `rasterize` combines vertex mapping with `coverage` to form a fragment domain. The function `instances` uses the same instance index to obtain inputs for positions and attributes. The instance count is the array’s live length. An empty array draws no instances. With `instances(mesh, items, project, payload, view, destination)`, `project` receives an additional value `view`, such as a light’s matrix. Only vertex expressions can use `instance`.
- Both functions accept `front(mesh)` or `back(mesh)` to draw only triangles facing toward or away from the viewer, respectively. Passing `mesh` draws both sides. A triangle faces the viewer when its vertices run counterclockwise on screen. Clip-space Y increases downward, so `(-1,-1), (-1,1), (1,1)` is counterclockwise and `(-1,-1), (1,1), (-1,1)` is clockwise. The library function `ortho` already flips Y. Models wound counterclockwise when seen from outside remain counterclockwise on screen.
- Projection returns a `vec4`. For color output, floating-point scalar and vector attribute fields interpolate according to position. With multiple samples, fields are evaluated at the pixel center. Near edges they can extend slightly beyond the range of the three vertices. Integer fields take the value of the triangle’s first vertex without interpolation. Every path through the fragment body must end in exactly one output or `discard`, and at least one path must produce output. An output cannot appear in a loop or have a statement after it. Branches can have separate outputs, as in `if (c) f.emit(x); else f.emit(y);`. One draw can use only one of `emit`, `over` and `add`. Depth-only draws output with `f.emit()` and can also use `discard` to drop a fragment.
  - The call `f.emit(value)` replaces the pixel. A single `vec4` image accepts a `vec3` or `vec4`. A `vec3` gets alpha 1. Other images require the exact pixel type.
  - Multiple images take one struct. Its fields go to the images in order and must match the respective pixel types.
  - The call `f.over(vec4)` blends a premultiplied color over the existing pixel using `src + (1-src.a)*dst` for all four components. The call `f.add(vec3)` adds RGB and preserves the existing alpha. Both require `vec4` images and composite in triangle submission order. For `unorm8` and `srgb8` images, output values are clamped to the range 0 to 1 before blending. For multiple images, pass a struct here too.
- The depth test uses strict less-than and updates writable depth on success. For fragment code without `discard` the depth test runs first. An occluded fragment skips execution and reports no out-of-bounds accesses in its body. Fragment execution order cannot serve as a general parallel synchronization mechanism.

The function `present` accepts images of any size. In a window it scales and centers the image, preserving the aspect ratio and filling the remaining area with black. Offscreen output uses the image’s own dimensions. The images in section 5.4 hold linear colors. Display converts to sRGB and clamps to the range 0 to 1 without tone mapping.

Images created with a color use 1440 × 1080 RGBA8 sRGB. Depth uses D32 floating point. Shadow depth measures 2048 × 2048. Viewport Y increases downward. Depth and depth clear values range from 0 to 1. VG uses four samples when both color and camera depth support them and one sample otherwise. Shadow depth uses one sample. VG resolves multisampled color to a single-sample image before sampling it. Camera depth permits neither sampling nor direct pixel reads. Section 5.4 gives the sampling rules. Sample coverage, floating-point interpolation and color quantization depend on the adapter. Image tests should specify the device, inputs, frame number and comparison method. Pixels need not match byte for byte on different devices.

### 8.2 Current built-ins and library functions

| Purpose | Functions and constraints |
|---|---|
| CPU timing and output | `nextFrame()`, `seconds()`, `deltaTime()`, `print(x)`, `clear(image,value)`, `present(image)` |
| Numeric and vector operations | `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `log`, `log2`, `pow`, `fract`, `floor`, `ceil`, `round`, `exp`, `abs`, `sign`, `sqrt`, `min`, `max`, `clamp`, `mix`, `smoothstep`, `mod`, `step`, `radians` and, in fragments, `dFdx`, `dFdy`, `fwidth` |
| Geometry | `dot`, `length`, `distance`, `normalize`, `cross`, `reflect`, `refract`, `transpose`, `inverse`, `mat4`. The angle for `rotateY` is in degrees. The library provides `ortho`, `perspective`, `cubeFace` and `shadowTest` |
| Images | `sample`, `tile`, `cube`, the CPU function `mipmaps` and the library functions `volume` and `copy`. For a fragment `f`, `f.pixel` is the pixel center as a `vec2`. The top-left pixel has center `(0.5,0.5)` |

Numeric functions operate componentwise on vectors (section 4). [math.vg](../lib/math.vg) declares the numeric and geometry functions. Only the standard library can use `extern gpu` to declare a hardware instruction. The rest are ordinary VG functions.

In the following table, `F` denotes `float` or any floating-point vector and `V` denotes a floating-point vector. All occurrences of `V` in a signature must have the same type. Arguments marked `F` can mix one vector type with `float`. Section 4 governs overload resolution. Integers can appear where `float` is expected.

| Signature | Result and domain |
|---|---|
| `sin(F)`, `cos(F)`, `fract(F)`, `floor(F)`, `exp(F)`, `abs(F)`, `sqrt(F)` | Return `F`, componentwise for vectors. Angles use radians. The value `fract(x)` is `x-floor(x)` and always less than 1. Square roots require nonnegative input |
| `tan(F)`, `atan(F)`, `atan(F,F)`, `log(F)`, `log2(F)`, `pow(F,F)` | Return `F` componentwise. The angle `atan(y,x)` of the point `(x,y)` ranges from −π to π. The arguments cannot both be zero. The natural logarithm `log` and base-2 logarithm `log2` require positive input. The power `pow(x,y)` requires `x>0` or both `x=0` and `y>0` |
| `abs(int)`, `min(int,int)`, `max(int,int)`, `clamp(int,int,int)` | Return `int`. At the minimum integer, `abs` wraps to the minimum integer itself. The call `clamp(x,low,high)` requires `low≤high` |
| `clamp(F,F,F)` | Computes `min(max(x,low),high)` and requires `low≤high` |
| `min(F,F)`, `max(F,F)` | Return the smaller or larger value, respectively |
| `ceil(F)`, `round(F)`, `sign(F)`, `asin(F)`, `acos(F)` | Round up, round to nearest with ties upward, return the sign as −1, 0 or 1, or compute the arcsine or arccosine. The inverse trigonometric functions here require inputs from −1 to 1 |
| `dFdx(F)`, `dFdy(F)`, `fwidth(F)` | Differences between neighboring pixels to the right and downward, and the sum of the absolute values of those differences. Calls outside draw fragments produce `E0101` |
| `mix(F,F,F)`, `smoothstep(F,F,F)` | The value `mix(a,b,t)` is `a+(b-a)*t`. For a smooth step each lower edge must be smaller than the corresponding upper edge. Clamp the normalized position to [0,1] to obtain `t`. The result is `t*t*(3-2*t)` |
| `radians(F)`, `mod(F,F)`, `step(F,F)` | Convert degrees to radians, compute `x-y*floor(x/y)` with `y≠0`, or compute `step(edge,x)`, which is 0 for `x<edge` and 1 otherwise. Rounding keeps `mod` in range. For `y>0` the result runs from 0 inclusive to `y` exclusive. For `y<0` the signs reverse. Accuracy deteriorates when `x/y` exceeds about a million |
| `length(V)`, `dot(V,V)`, `normalize(V)`, `cross(vec3,vec3)` | Length and dot product return floating-point scalars. Normalization requires a nonzero vector and preserves its type. Keep vector lengths roughly between 1e-18 and 1e18 to avoid overflow or rounding to zero when squaring. The cross product returns `vec3` |
| `distance(V,V)` | Distance between two points |
| `reflect(V,V)` | Computes `v-2*dot(n,v)*n`. The second argument `n` should be a unit vector |
| `refract(V,V,float)` | Direction of the unit vector `v` after crossing a surface with normal `n`. The third argument is the ratio of the refractive indices on the two sides. Total internal reflection gives the zero vector |
| `transpose(mat4)`, `inverse(mat4)`, `rotateY(vec3,float)` | Return the transpose, the inverse or the vector rotated about the Y axis by the given number of degrees. Inversion requires an invertible matrix |
| `mat4*vec4`, `mat4*mat4` | Matrix multiplication. The product `(a*b)*v` applies `b` first and then `a` |
| `mat3{x,y,z}`, `mat3*vec3`, `mat3*mat3`, `transpose(mat3)` | A library struct with three `vec3` fields as columns. A program may declare its own `mat3`. Write the upper-left 3×3 part of a `mat4` as `mat3{m.x.xyz,m.y.xyz,m.z.xyz}` |
| `tangentFrame(vec3)` | Returns a rotation matrix of type `mat3` whose third column is the given unit vector |
| `perspective(eye,target,fovY,aspect,near,far)` | A `mat4` looking from `eye` toward `target`. The full vertical field of view `fovY` is in radians, `aspect` is width divided by height and `0<near<far`. Depth is 0 at `near` and 1 at `far`. Orientation follows `ortho` |
| `cubeFace(eye,face,near,far)` | A `mat4` looking from `eye` through cube face `face`, numbered 0 to 5. Depth follows `perspective`. A point `p` drawn into `m[face]` with this matrix is sampled with `cube(m,p-eye)`. Cube faces reverse left and right, so use `back(mesh)` to keep the triangles normally selected by `front(mesh)` |
| `shadowTest(shadow,view,p,n)` | Library function returning the fraction of light reaching `p`, averaged over 5×5 pixels of `shadow`. The matrix `view` drew the shadow map and `n` is the unit normal. To prevent self-shadowing, first move `p` along `n` by 0.021 world units, then subtract 0.00035 from the depth. Positions outside the map, beyond the far plane or behind the light give 1 |
| `shadowTest(shadows,k,view,p,n)` | As above with layer `k` of `Images<float>`. Out-of-range `k` selects the nearest layer. For a point light with six faces, choose the face using the offset position `p+0.021*n` to avoid light leaks at seams |
| `copy(z,&a)` | Library function storing depth image `z` in an `Image<float>` of the same size, as in `copy(z,&shadows[k])`. A size mismatch produces `E0201`. Use `f32` for `a` because the default format lacks precision for depth comparisons |
| `volume(m,vec3)` | Library function treating `n` layers of `Images` as volume slices and interpolating in x, y and z. Each coordinate covers the volume from 0 to 1. Layer `k` has its center at `(k+0.5)/n`. Coordinates outside the volume select the nearest boundary value. Reads only level 0 and returns the pixel type |
| `linear(F)` | Library function converting colors chosen in display space (sRGB) to linear values using the exact transfer function. Components range from 0 to 1 |
| `sample(image,vec2)`, `sample(image,vec2,float)`, `tile(image,vec2)`, `tile(image,vec2,float)` | Return the pixel type. The third argument selects the level (section 5.4) |
| `cube(images,vec3)`, `cube(images,vec3,float)` | Return the pixel type. The third argument selects the level (section 5.4) |

Both targets support `vec2`, `vec3` and `vec4` in CPU and GPU functions, including array elements and record fields. On `native`, using `mat4` or `ivec2` in a GPU function produces `E0102`. See [instructions.cpp](https://github.com/Kaiyao-Ge/vg-api/blob/main/compiler/instructions.cpp) for the implementation of each target’s instructions.

### 8.3 Frames

The call `nextFrame()` finishes the previous frame. When the frame limit is reached or the window closes, it returns false and continues returning false on subsequent calls. Otherwise it starts a new frame. Diagnostics number frames from 1. On the first frame both `seconds()` and `deltaTime()` return 0. Offscreen and compute-only loops advance in fixed steps of 1/60 of a second. Interactive windows use the run-time clock. A standalone program without a window runs one frame by default. A program calling `argumentCount` or `argument` from the argument library interprets `--frames` itself and decides when to stop. The runtime then drops the default limit.

A program can use `clear`, computation, `mipmaps` and drawing outside a frame. The call `present` requires an active frame. In a standalone graphics program with `main` and no call to `nextFrame`, VG starts a frame automatically on entry to `main`.

Each explicit graphics frame can present at most one color image while active. A frame without a presentation keeps the last picture. An offscreen program with `main` may finish without presenting any image. In that case it exports nothing. A program without `main` omits `present`. It automatically displays the last color image drawn at the end of its single frame. An offscreen run exports only the last presented image and only after successful completion. A later error cannot roll back frames already presented successfully.

A window can be resized or minimized. The function `present` scales and centers the image to fit the window, preserving its aspect ratio and filling the rest with black. When the window is minimized, `nextFrame()` waits for it to be restored before returning.

<a id="s9"></a>
## 9 Host modules and external functions

### 9.1 Calling VG from C++

The command `vg_add_module(target source.vg entry...)` selects a target and a set of exports. The C++ host includes the generated `vg_module.hpp`, starts a session with `vg::run(options, callback)` and calls VG through the module passed to the callback. The header provides the interface. The program’s shared library in the same directory contains the functions. Each `vg::run` initializes its own globals. Two active sessions can take turns calling the same module. A resident array belongs only to the session that created it. The runtime can reuse the same compute functions as a standalone program. Unexported drawing functions unreachable from the entry points do not prevent use of the module on a compute target. The entire source file must still pass front-end checks.

1. The public interface currently accepts `int`, `float` and contiguous one-dimensional arrays of either type. An exported function can use `reshape` internally for multidimensional computations. CPU exports can return a scalar or `void`. Directly exported GPU entry points return `void`. External declarations, reserved internal names and C++ keywords cannot be exported directly. The generated header reports an error if an export name is a macro in the host. Recompile the host after changing the signature of an export or external function. An old host reports an error when loading the new module. Exported VG functions can call external functions.
2. VG borrows ordinary vectors and spans only for the duration of a call. The range must be nonempty, its length must fit in a positive `int` and the element type must match the parameter. The same address range with the same type can go to multiple read-only parameters and at most one writable parameter in the same call. Read-only parameters retain the values at call entry. Partial overlap is an error. Read-only arguments can be spans of const elements. Writable parameters require writable data and the length written back must equal the input length. During the call the host must not concurrently access, move or free this memory.
3. VG takes inputs on entry and delivers any required writebacks to the host before normal return. It checks for VG computation errors before writing borrowed arrays back. After return, the caller cannot rely on the runtime continuing to track an external array. A host memory failure can leave writeback of several arrays partially complete.
4. The call `sim.array(data)` copies the input into a persistent object. The call `sim.array<int>(n)` creates a new array of zeros. A persistent handle belongs only to its originating session. The call `sim.values(a)` obtains an independent copy as of that call. Persistence across calls does not guarantee continuous residence in a particular device’s memory.
5. On successful return from a module, arguments and results must satisfy the language rules. Internal computations with no observable result or pending error may finish later. Failure raises an exception in the host. Each error is reported once. Globals and persistent objects have no rollback guarantee. The session remains valid and the host can catch the exception and call the module again.

### 9.2 Calling native functions from VG

An external declaration supplies only a signature. Its name shares the scope of other top-level declarations in the compilation unit. Only CPU code can make the call. An external function cannot expand into a GPU region or be exported directly to the host. VG evaluates all arguments first according to section 4. The call can affect state outside the device. It must execute once as specified by the source even if it takes no arrays and its result goes unused. A call in an unselected branch executes zero times.

```cpp
extern cpu int convert(in Array<float> source, out Array<int> pixels, float scale);
extern cpu void offset(inout Array<int> pixels, int amount);
extern cpu string label(int number);
```

| VG parameter | What the native function receives | After successful return |
|---|---|---|
| `int`, `float`, `string` | A copy of a number or a read-only string | Argument unchanged |
| `in Array<T>` | A read-only contiguous sequence of the current live elements | No writeback |
| `out Array<T>` | A writable contiguous sequence initialized to zero without reading old contents | Replaces the entire live range |
| `inout Array<T>` | A writable contiguous sequence of the current live elements | Replaces the entire live range |

Here `T` is limited to `int` and `float`. Arrays can have multiple dimensions. An array must declare an access direction. A scalar must omit it. The length is the live length at call time and can be zero. Never dereference the pointer when the length is zero. A borrow cannot change capacity, live length, tail contents or object identity. A selected array supplies its own first element and local length. Several `in` parameters may overlap. Before entering native code, VG checks the actual ranges on each logical array. Overlap with any `out` or `inout` argument produces `E0302`. Disjoint rows of one array are allowed.

A native function borrows the context, strings, arrays and result slot for the current call only. It must stay in bounds and must never retain pointers, continue access asynchronously, reenter the current session or let exceptions cross the C boundary. Native implementations are trusted code. VG cannot enforce these obligations. The explicit directions `in`, `out` and `inout` let VG infer dependencies and choose transfer directions without requiring the caller to know where data is stored.

### 9.3 Static C ABI

For each reachable external declaration, the generated `vg_native.h` declares a symbol named `vg_ext_name`, or `vg_lib_name` for declarations in `lib/`, where `name` is the function name. C++ implementations use C linkage. The first parameter is an opaque `vg_context*`, followed by the VG arguments expanded in order. A one-dimensional array expands to a pointer and an `int32_t` element count. A multidimensional array expands to a pointer and the length of each dimension. An `in` pointer points to const data. For a non-`void` function, a final result pointer receives the return value.

```c
int32_t vg_ext_convert(vg_context*, const float*, int32_t, int32_t*, int32_t, float, int32_t*);
int32_t vg_ext_offset(vg_context*, int32_t*, int32_t, int32_t);
int32_t vg_ext_label(vg_context*, int32_t, const char**);
```

The declaration site determines who supplies the implementation. VG implements functions declared in files under `lib/`. The user supplies other external functions, even those with the same name as a standard library function. Building a standalone application fails if a user implementation is missing.

VG `int` maps to `int32_t`, `float` to a 32-bit C `float` and `string` to a NUL-terminated UTF-8 `const char*`. A string returned by native code must remain valid after return until VG finishes copying it. Static storage or storage valid until the next call suffices. An empty string is legal. A null pointer is invalid. VG validates and copies the string immediately on return without taking ownership.

The C return value is a status code. Zero indicates success, in which case the implementation must fill in any declared result. A nonzero code indicates failure. Native code can record a reason with `return vg_error(ctx, "message");`. If the status indicates failure, the returned string is invalid or the alias check fails, VG publishes neither the array changes nor the result of the call. External effects such as file operations that already took place cannot be undone. Writeback has no transactional guarantees in the event of device loss or resource exhaustion.

### 9.4 Applications and the standard library

A standalone application locates compiled resources relative to its program directory. Relative paths passed to the application start in the process working directory. The launcher handles `--device`, `--storage` and `--headless`. Applications that do not call the argument library can also use `--size WIDTHxHEIGHT` to set the initial window size, which defaults to 960 × 720. Without a window this sets the values of `windowWidth()` and `windowHeight()`, which default to 1440 × 1080. Applications using the argument library receive the remaining arguments starting at index 0, excluding the executable name. Programs without such calls use the runner’s `--frames` limit. Each standalone run creates one session.

- [system.vg](../lib/system.vg) provides argument access, conversions between integers and strings, and operations on paths, directories and text files. The entire string passed to `parseInt` must be an in-range decimal integer with an optional leading minus sign. The functions `readText`, `writeText` and `appendText` use the host’s text line endings. An argument index out of range, invalid text, a file error or an explicit `fail` terminates the current call.
- [image.vg](../lib/image.vg) returns PNG width and height as two integers. The function `readPng` rechecks the dimensions and writes exactly `4*w*h` integers from 0 to 255, top to bottom and left to right, with red, green, blue and alpha in that order for each pixel. The function `writePgm` takes exactly `w*h` integers from 0 to 65535 and writes a 16-bit P5 file, high byte first. The call `readImage(path)` returns an `Image<vec4>` in linear color. The call `writePng(path,image)` converts back to sRGB and clamps to the range 0 to 1. Alpha passes through unchanged and is never multiplied into the color. The function `previewPath` sets the output path for the offscreen image on successful completion.
- [input.vg](../lib/input.vg) samples input once per successfully started window frame. Keys use Windows virtual-key codes. Mouse buttons 1 and 2 are left and right. A pressed key or button returns 1. A key pressed and released between samples still reads as 1 at the next sample. Coordinates are pixels in the most recently presented image, increasing rightward and downward from the top left. Before the first presentation they are window pixels. Outside the image the pointer coordinates are -1. With no window or an unfocused window all keys read as 0 and coordinates as -1. The functions `windowWidth()` and `windowHeight()` return the pixel dimensions of the window’s content area at the start of the frame. After a resize, the program chooses which images to recreate. Section 8.3 covers timing.

The file `system.vg` also provides headerless little-endian binary32 array I/O. Each element occupies 4 bytes. Reads and writes accept only finite values. The call `floatCount(path)` checks that the byte count is divisible by 4 and the element count fits in an `int`. The call `loadFloats(path, limit)` checks that the count is between 1 and `limit` before creating the array. The call `readFloats(path, dst)` requires exactly as many elements as the destination’s live length. Extra data, truncation or invalid numbers cause failure without writeback. Applications define their own record structure, versioning and content validation.

File writes read only the live range of an array. The function `writeFloats` overwrites the file and `appendFloats` appends to it. Neither can roll back bytes already written if a disk write fails. The call `replaceFloats(path, src)` first checks all elements, then creates a temporary file exclusively in the same directory and writes to it. After a successful close it atomically renames the file to `path`. A failed call leaves any existing file at `path` unchanged. Replacement affects only the directory entry at `path`. For a symbolic link it replaces the link itself. Other hard links still point to the old file. The new file can have different permissions. The operation does not guarantee durability after power loss.

<a id="s10"></a>
## 10 Errors and diagnostics

### 10.1 Observation boundaries

Suppose a program runs `print(42); step(a,b); print(91);` and an access that actually executes in `step` goes out of bounds. The valid output prefix is `42` and execution ends in error. Printing `91` afterward is forbidden even though the value is independent of the out-of-bounds element. If the error can be proven before execution, the implementation may reject the entire program. In that case there is no run-time output.

The runtime can detect errors at different times. By each boundary below it must check all preceding computations that could fail and whose status is still unknown.

| Boundary | Action forbidden on failure |
|---|---|
| The CPU takes a result with pending checks for further computation | Delivering a placeholder used by a bounds check as a successful result |
| `print` | Printing the current value, even a constant independent of the failed computation |
| `present`, automatic display, `nextFrame` | Presenting the failed frame, entering the next frame or sending the failed image outside the program |
| Call to `extern cpu` | Entering native code, writing files, querying input or starting any other external effect |
| Return from an exported call to C++, or `values` | Returning normally with a result, publishing changes to borrowed arrays or providing a failed snapshot |
| Normal session exit | Treating a failure that has yet to be observed explicitly as success |

Completed external effects stand. No new effects may become visible past the failure boundary. The runtime need not wait immediately after each kernel. It can check early, batch checks together or initiate a check when its bounded record space fills up. Device work may already have written other elements before the error was detected. The program cannot rely on those contents. Failure provides no global rollback.

### 10.2 Diagnostic codes and source locations

| Code | Meaning | Where to look first |
|---|---|---|
| `E0101` | Source, name, type or front-end call rule error | Name, arguments and expected type at the indicated location |
| `E0102` | Reachable operation unsupported by the selected target | Exported entry points, reachable functions, types and graphics features |
| `E0201` | Array index outside the live range | Read or write site, actual index and live length or shape at that time |
| `E0202` | Invalid iteration domain, capacity or shape | Count, destination capacity, input length relationships or device dispatch limit |
| `E0103` | Invalid writable borrow or modification of a read-only parameter | Argument, parameter or conflicting access sites |
| `E0203` | Parallel write conflict or illegal aliasing in a filter | Failing write and conflicting element |
| `E0301` | Native function failure, null string pointer or invalid UTF-8 returned | Function name, reason or status code and VG call site |
| `E0302` | Overlapping ranges of one object in an external call with at least one writer | Function name, conflicting borrows and VG call site |
| `W0101` | Warning. [`steady`](#steady) cannot reuse a result | Variable name at the declaration and calls that assign to it |

Diagnostic codes are independent of the exact English wording. The parser, analysis checks that carry codes, dynamic subscript and range checks and confirmed parallel conflicts use these codes. File system, toolchain, device and window errors, some host bindings and some graphics conditions still use implementation-specific messages. A nonzero exit alone cannot establish that the expected language error occurred.

For an index error during execution, the diagnostic should include the original VG location, source line, actual index and live length. Lines and columns start at 1. Columns count source characters. A Chinese character counts as one column and tabs expand only for display. File paths are relative to the program directory, as in `../part.vg`. Standard library paths take the form `vg/lib/graphics.vg`. Only files on another drive use absolute paths. Compute iterations, vertex indices and pixel coordinates start at 0. Frame numbers start at 1 and are omitted outside a frame. Diagnostics include actual call sites where needed. Here is a failed access in a computation.

```text
VG E0201  GPU array index out of bounds (index 4, length 4)
  step.vg:3:27 in step()
            if (i>0) dst[i] = src[i+delta];
                              ^
  frame 2
  iteration 3
  called from app.vg:4:5 in run()
  called from app.vg:13:9 in main()
```

For multidimensional arrays, diagnostics list the full index, the shape and the first dimension out of bounds. For loops with several variables they list each variable’s value.

```text
VG E0201  GPU array index out of bounds (index [3, -1], shape [4, 4], axis 1)
  ...
  iteration (3, 0)
```

In the first example, `iteration 3` identifies the iteration of the parallel loop body. The actual array index is `4`. The condition `i>0` guards only the left edge. To skip a write when the index passes the right edge, first compute `int j = i + delta;` and then nest the tests as `if (j >= 0) if (j < src.length()) dst[i] = src[j];`. If the algorithm needs zero at the edge, write zero in the out-of-bounds branch. The first approach preserves the existing `dst[i]` and the second replaces it with zero.

Diagnostics currently record the execution domain that triggered the check. After expansion, an internal loop’s index can differ from the element index in the user’s stream. Graphics checks use the shading stage’s vertex index or pixel coordinates. Errors in sequential CPU code have no iteration number. The call site gives the most recent CPU call. An inlined region can also report its expansion site.

When several iterations fail together, reporting one genuine, complete error is sufficient. A diagnostic must never combine indices, lengths and locations from different iterations. There is no guarantee that the lowest index will be reported first. Backends can choose different errors when several independent errors have no defined order. Differential tests compare error categories and observable output prefixes using unambiguous failures.

### 10.3 Compiler and runtime requirements

A standalone program consists of a launcher and the program library and data in `resources/`. The operating system loads `app.dll`, `app.so` or `app.dylib`. The runtime first checks the internal descriptor’s version and length, then its intended use, target and function table. A C++ module must also match the signatures of exports and reachable external functions used when compiling the host. After validation the runtime binds the functions. Initialization runs once per session. The descriptor is private to the matching compiler and runtime.

Source locations are metadata and play no part in expression equality. Optimizations that replace expressions or introduce temporaries must keep a user’s subscript associated with its original location instead of a line of generated SPIR-V or LLVM IR. The runtime uses the call record for the actual dispatch when reporting an error, even when the same kernel runs several times in a frame. In the `plan.ir` written by `vg emit --after plan`, `valid` denotes an index check and `checked_count` a dispatch range check. The number after `@` at the end of a node refers to a source location in the same file. Numbers can change between builds.

The GPU currently returns one error record of 16 words of 32 bits each. The host retains the source. VG keeps the last 6 levels of CPU calls and accumulates at most 1024 dispatches with checks before initiating a check. When nothing needs checking, an observation boundary need not read the diagnostic buffer. These limits are implementation choices.

<a id="s11"></a>
## 11 Implementation limits and verification

### 11.1 Target capabilities

| Capability | Vulkan (`vulkan`) | CPU (`native`) |
|---|---|---|
| Ordinary scalars, structs with scalar fields, numeric arrays, CPU records containing arrays and CPU control flow | Yes | Yes |
| `float` forms of `exp`, `sqrt`, `abs`, `floor`, `sin`, `cos`, `tan`, `atan`, `log`, `log2`, `pow` and `clamp` | Yes | Yes |
| Live lengths, scalar streams, filtering, scans and reductions | Yes | Sequential loops |
| `vec2`, `vec3`, `vec4` | Yes | Yes |
| `mat4`, `ivec2` | Yes | CPU functions only |
| Meshes, images, drawing and windows | Yes. Windowing is available on Windows, on Linux with X11 and on macOS with AppKit | No |
| Storage policy selection and indirect graphics dispatch | Yes | Not applicable |
| CPU strings, external C functions and standalone compute programs | Yes | Yes |
| C++ module exports | Yes | Yes |

Vulkan is the only GPU target. The `native` target runs `gpu` loops on the host. Both targets use the same LLVM backend for CPU code. See [Building VG and release packages](install.md).

Resource limits depend on the device and execution environment. Vulkan packs global values, entry point value parameters and call IDs for checks into one block. Batches with error reporting need one extra 32-bit word. Blocks up to 128 bytes use push constants. For larger blocks the compiler uses a buffer, subject only to the device’s size limit for one storage buffer. This compile-time choice is the same for all devices.

Binary meshes use the current layout. Each `int` and `float` occupies 4 bytes. A `vec2` occupies 8 bytes aligned to 8, a `vec3` occupies 12 bytes aligned to 16 and a `vec4` occupies 16 bytes aligned to 16. Fields are aligned in declaration order. The struct stride rounds up to a multiple of the largest field alignment. Never infer this layout from the host’s default struct padding.

### 11.2 Independent reference checks

The source interpreter (`tests/reference.py`) parses the test subset directly. It has its own lexer, parser and evaluator. It copies arrays by value, records each iteration’s own changes and merges them at loop exit. It never reads VG compiler IR, calls the code generator or runs kernels generated from the standard library. Both compilation targets share a front end. Comparing their outputs alone cannot rule out errors in shared optimizations.

The reference subset covers bounded, single-file programs known to type-check. It includes ordinary functions, local control flow, array values, writable borrows, array prefixes, nested records, whole-array results with inferred capacity, subscripts, parallel loops, `map`, `filter`, `sum`, `min`, `max`, `dot`, `scan` and observable errors. Length inference before the first result is published covers only filters, maps and scans defined directly from global arrays. The interpreter does not validate the full declaration type system or simulate graphics, imports, arbitrary generics, real clocks, strings, native calls or the C++ ABI. Borrow and parallel access checks cover only paths actually taken. A sample the interpreter rejects or cannot evaluate cannot count as a backend pass.

For the same source, the differential tool (`tests/differential.py`) compares the length, order and values of the output sequence and the error code. Integers must match exactly item by item. For the current floating-point samples, the absolute difference between printed decimal results must be at most `max(1e-6, 1e-5 × max(|a|, |b|))`. This allows for print rounding and differences in operation order for these samples. Nonfinite results, ill-conditioned sums and different numerical algorithms require separate comparison criteria.

```powershell
python -m tests test_reference test_diagnostics test_differential
python -m tests.differential --targets native vulkan --extended
```

The first command tests `native` by default. Set `VG_TEST_VULKAN` to a substring of a device name to include Vulkan. The second command explicitly requires both targets and fails if a tool or device is missing. The option `--seeds 12 13` selects random programs. Fixed cases still run. On a semantic difference the tool keeps the original program, removes independent input rounds one at a time and saves the reproducer in `build/differential/`. This limited reduction cannot guarantee a globally minimal program.

### 11.3 Rules and regression tests

| Rule | Where to check it |
|---|---|
| External declarations, access directions, short-circuiting, native failures and relocatable applications | Language tests (`tests/test_native.py`) and interop tests (`tests/test_app.py`) |
| Imports, entry points, cross-language borrowing and writeback | Module tests (`tests/test_modules.py`) and CPU and Vulkan heat diffusion (`tests/test_targets.py`) |
| Floating-point fields, file records, recovery and input replay | Fluid simulation and independent numerical reference (`tests/test_fluid.py`) |
| Types, calls, elementwise fusion and intermediate results | Compilation and execution (`tests/test_demo.py`) and function composition (`tests/test_composition.py`) |
| Argument snapshots, evaluation order and dynamic dispatch | Value semantics (`tests/test_values.py`) |
| Return storage, `steady` calls, input and result changes | Array returns (`tests/test_return_storage.py`), reuse (`tests/test_steady.py`) and differential tests (`tests/test_differential.py`) |
| Object lifetimes, storage replacement and contiguous access | Lifetimes (`tests/test_lifetime.py`), storage (`tests/test_storage.py`) and transfers (`tests/test_movement.py`) |
| Guarded subscripts, aliasing and parallel conflicts | Access analysis (`tests/test_access.py`) and independent interpreter tests (`tests/test_reference.py`) |
| CPU records with arrays, construction and return values | Record returns and borrowing (`tests/test_record_returns.py`) and [micrograd](../examples/compute/micrograd/engine.vg) |
| Array prefixes and nested records at call boundaries | Value, borrow and evaluation order tests (`tests/test_prefix.py`, `tests/test_composites.py`) |
| Array values, borrowing and parallel versions | Independent interpreter compared with each backend (`tests/test_versions.py`), proofs of in-place updates compared with enumeration (`tests/test_disjoint.py`) and fluid regression tests (`tests/test_fluid.py`) |
| Variable lengths, filtering, scans and reductions | Lengths (`tests/test_lengths.py`), equal-length relationships (`tests/test_domains.py`), filtering (`tests/test_filter.py`), scans (`tests/test_scan.py`) and reductions (`tests/test_reductions.py`) |
| Instances, frame history and presentation | Instances (`tests/test_instances.py`), two views (`tests/test_views.py`) and heat diffusion (`tests/test_heat.py`) |
| Locations, frames, output prefixes before errors, automatic generation and reduction | Diagnostics (`tests/test_diagnostics.py`) and differential tests (`tests/test_differential.py`) |

A new feature that changes program meaning should specify the results of valid programs, behavior on invalid or boundary inputs, support on each target and reproducible tests. A change in implementation strategy that preserves the language should continue to pass the same observable behavior tests.
