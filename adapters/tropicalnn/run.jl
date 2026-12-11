# Run TropicalNN.jl on every conformance case that asks for it (decision 006).
#
# Input:  /suite/<case>/{case.json, network.json}   (network.json: exact "p/q" weights)
# Output: /out/<case>/tropicalnn.json
#
# Both of TropicalNN.jl's modes are run: OscarMode is exact, HiGHSMode works in Float64 with its
# default tolerance. Regions are reported with their affine maps so the oracle can match them one
# by one. Each computation runs on a worker process; one that exceeds the time limit is killed
# and replaced, and the case is recorded as a timeout.

using Distributed
using JSON
import Pkg

const TIME_LIMIT = parse(Float64, get(ENV, "CASE_TIME_LIMIT", "600"))
const TROPICALNN = Base.UUID("45302f6a-f5d4-4eaf-9bda-c9ca7b62f2bc")

const WORKER_CODE = quote
    using TropicalNN

    parse_q(s::AbstractString) = (p = split(s, "/");
        Rational{BigInt}(parse(BigInt, p[1]), parse(BigInt, p[2])))
    format_q(x::Rational) = string(numerator(x), "/", denominator(x))
    format_q(x::Integer) = string(x, "/1")
    format_q(x::AbstractFloat) = format_q(Rational{BigInt}(x))  # the float's exact value

    function load_network(doc)
        layers = Any[]
        n_layers = length(doc["layers"])
        for (k, layer) in enumerate(doc["layers"])
            w = reduce(vcat, [permutedims(parse_q.(row)) for row in layer["weight"]])
            b = parse_q.(layer["bias"])
            push!(layers, AffineLayer(Matrix{Rational{BigInt}}(w), Vector{Rational{BigInt}}(b)))
            k < n_layers && push!(layers, ActivationLayer(relu(), length(b)))
        end
        return NeuralNetwork(layers...)
    end

    function regions_of(doc, mode_name)
        network = load_network(doc)
        mode = mode_name == "oscar" ? OscarMode() : HiGHSMode()
        t0 = time()
        regions = linear_regions(network; mode = mode)
        seconds = time() - t0
        described = [Dict(
                         "cells" => length(region),
                         "matrix" => [[format_q(v) for v in row]
                                      for row in eachrow(first(region).matrix)],
                         "offset" => [format_q(v) for v in first(region).offset]
                     ) for region in regions]
        return Dict("mode" => mode_name, "status" => "ok", "count" => length(regions),
            "regions" => described, "seconds" => seconds)
    end
    nothing  # evaluated on the worker; nothing to send back
end

const OS_PIDS = Dict{Int, Int}()

function start_worker()
    pid = only(addprocs(1; exeflags = "--project=$(Base.active_project())"))
    Distributed.remotecall_eval(Main, pid, WORKER_CODE)
    OS_PIDS[pid] = remotecall_fetch(getpid, pid)
    return pid
end

# A worker busy computing does not read messages, so neither `isready` on its future nor
# `rmprocs` returns until it finishes. The wait runs on a local task instead, and a worker past
# its time limit is killed through the operating system.
function kill_worker(pid)
    ccall(:kill, Cint, (Cint, Cint), OS_PIDS[pid], 9)  # SIGKILL via libc; no kill binary
    rmprocs(pid; waitfor = 0)
    delete!(OS_PIDS, pid)
end

function run_mode(pid, doc, mode_name)
    t0 = time()
    # The closure resolves `regions_of` on the worker, where WORKER_CODE defined it.
    future = remotecall((d, m) -> Main.regions_of(d, m), pid, doc, mode_name)
    waiter = @async fetch(future)
    if timedwait(() -> istaskdone(waiter), TIME_LIMIT; pollint = 0.5) === :timed_out
        kill_worker(pid)
        return Dict("mode" => mode_name, "status" => "timeout",
                   "seconds" => time() - t0), start_worker()
    end
    try
        return fetch(waiter), pid
    catch err
        inner = err isa TaskFailedException ? err.task.exception : err
        inner = inner isa RemoteException ? inner.captured.ex : inner
        message = sprint(showerror, inner)
        return Dict("mode" => mode_name, "status" => "error", "error" => message,
                   "seconds" => time() - t0), pid
    end
end

function main()
    revision = string(Pkg.dependencies()[TROPICALNN].git_revision)
    pid = start_worker()
    for case in sort(readdir("/suite"))
        dir = joinpath("/suite", case)
        isfile(joinpath(dir, "case.json")) || continue
        spec = JSON.parsefile(joinpath(dir, "case.json"))
        "tropicalnn" in spec["tools"] || continue
        # Resume: a case already written by an earlier run of the same suite is kept.
        isfile(joinpath("/out", case, "tropicalnn.json")) && continue
        doc = JSON.parsefile(joinpath(dir, "network.json"))
        runs = Any[]
        for mode_name in ("oscar", "highs")
            result, pid = run_mode(pid, doc, mode_name)
            push!(runs, result)
        end
        out = Dict("tool" => "tropicalnn", "revision" => revision,
            "julia" => string(VERSION), "case" => case,
            "time_limit_seconds" => TIME_LIMIT, "runs" => runs)
        mkpath(joinpath("/out", case))
        open(joinpath("/out", case, "tropicalnn.json"), "w") do io
            JSON.print(io, out, 1)
        end
        println(case, ": ",
            join([string(r["mode"], "=", get(r, "count", r["status"])) for r in runs], " "))
        flush(stdout)
    end
end

main()
