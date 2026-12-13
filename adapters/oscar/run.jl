# Recompute dual subdivisions with polymake, through Oscar (decision 008).
#
# Input:  /in/polynomials.json, written by scripts/tropical_objects.py
# Output: /out/oscar.json
#
# For every polynomial, polymake's regular subdivision of the exponents is compared with the one in
# the file: the monomials it uses as vertices and every maximal cell. Polymake takes the lower
# hull of the lifted points, so the weights are the negated coefficients (max becomes min).
#
# Runs in the TropicalNN.jl image, whose manifest pins Oscar.

using TropicalNN, JSON
const Oscar = TropicalNN.Oscar

to_q(s) = (p = split(s, "/"); Oscar.QQ(parse(BigInt, p[1]), parse(BigInt, p[2])))

function check(doc)
    points = reduce(vcat, [permutedims(to_q.(a)) for a in doc["exponents"]])
    if size(points, 1) == 1
        return Dict("name" => doc["name"], "status" => "single monomial")
    end
    t0 = time()
    weights = [-to_q(c) for c in doc["coefficients"]]
    subdivision = Oscar.subdivision_of_points(points, weights)
    found = Oscar.maximal_cells(Oscar.IncidenceMatrix, subdivision)
    cells = [sort(collect(Int, Oscar.row(found, i)) .- 1) for i in 1:Oscar.nrows(found)]
    # Indices in the file start at 0. Every listed monomial is irredundant, so cells must match as
    # sets of indices with nothing left over.
    expected = Set(Vector{Int}.(doc["cells"]))
    return Dict("name" => doc["name"], "status" => Set(cells) == expected ? "agree" : "differ",
        "cells" => length(cells), "expected_cells" => length(expected),
        "monomials" => length(reduce(union, cells)), "seconds" => time() - t0)
end

function main()
    doc = JSON.parsefile("/in/polynomials.json")
    results = []
    for polynomial in doc["polynomials"]
        push!(results, check(polynomial))
        println(results[end]["name"], ": ", results[end]["status"])
        flush(stdout)
    end
    open("/out/oscar.json", "w") do io
        JSON.print(io, Dict("commit" => doc["commit"], "julia" => string(VERSION),
            "oscar" => string(pkgversion(Oscar)), "results" => results), 1)
    end
    return any(r -> r["status"] == "differ", results) ? 1 : 0
end

exit(main())
