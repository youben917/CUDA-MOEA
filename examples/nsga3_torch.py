import cuda_moea as cm


algorithm = cm.NSGA3(
    population_size=16384,
    max_generations=4001,
    problem=cm.DTLZ1(dimension=500, objectives=3),
    seed=2887,
    device="cuda:0",
    progress_interval=1000,
    save_data="output/nsga3_dtlz1",
    save_interval=1000
)
result = algorithm.run()
print(f"time={result.total_ms} ms")
