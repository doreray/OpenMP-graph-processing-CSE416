#include "bfs.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <cstddef>
#include <omp.h>

#include "../common/CycleTimer.h"
#include "../common/graph.h"

#define ROOT_NODE_ID 0
#define NOT_VISITED_MARKER -1

void vertex_set_clear(vertex_set* list) {
    list->count = 0;
}

void vertex_set_init(vertex_set* list, int count) {
    list->max_vertices = count;
    list->vertices = (int*)malloc(sizeof(int) * list->max_vertices);
    vertex_set_clear(list);
}

// Take one step of "top-down" BFS.  For each vertex on the frontier,
// follow all outgoing edges, and add all neighboring vertices to the
// new_frontier.
//
// Parallelized over the frontier so a vertex is claimed with a CAS on distances[], 
// so exactly one thread adds it to the new frontier. Each thread collects discoveries in a small private
// buffer and reserves space in new_frontier with one atomic add per buffer flush
#define TD_LOCAL_BUF 512

void top_down_step(
    Graph g,
    vertex_set* frontier,
    vertex_set* new_frontier,
    int* distances)
{
    if (frontier->count <= 0) {
        return;
    }

    const int next_level = distances[frontier->vertices[0]] + 1;
    const int* __restrict starts = g->outgoing_starts;
    const Vertex* __restrict edges = g->outgoing_edges;
    const int n = g->num_nodes;
    const int m = g->num_edges;
    const int* __restrict fverts = frontier->vertices;
    int* __restrict out = new_frontier->vertices;
    int* out_count = &new_frontier->count;
    const int fcount = frontier->count;

    #pragma omp parallel if (fcount > 256)
    {
        int buf[TD_LOCAL_BUF];
        int nbuf = 0;

        #pragma omp for schedule(dynamic, 64) nowait
        for (int i = 0; i < fcount; i++) {
            int node = fverts[i];
            int start_edge = starts[node];
            int end_edge = (node == n - 1) ? m : starts[node + 1];

            for (int e = start_edge; e < end_edge; e++) {
                int outgoing = edges[e];
                // we will skip the CAS when we know that it will surely fail
                if (distances[outgoing] == NOT_VISITED_MARKER &&
                    __sync_bool_compare_and_swap(&distances[outgoing], NOT_VISITED_MARKER, next_level)) {
                    buf[nbuf++] = outgoing;
                    if (nbuf == TD_LOCAL_BUF) {
                        int idx = __sync_fetch_and_add(out_count, nbuf);
                        memcpy(out + idx, buf, sizeof(int) * nbuf);
                        nbuf = 0;
                    }
                }
            }
        }

        if (nbuf > 0) {
            int idx = __sync_fetch_and_add(out_count, nbuf);
            memcpy(out + idx, buf, sizeof(int) * nbuf);
        }
    }
}

// Implements top-down BFS.
//
// Result of execution is that, for each node in the graph, the
// distance to the root is stored in sol.distances.
void bfs_top_down(Graph graph, solution* sol) {

    vertex_set list1;
    vertex_set list2;
    vertex_set_init(&list1, graph->num_nodes);
    vertex_set_init(&list2, graph->num_nodes);

    vertex_set* frontier = &list1;
    vertex_set* new_frontier = &list2;

    // initialize all nodes to NOT_VISITED
    #pragma omp parallel for schedule(static)
    for (int i=0; i<graph->num_nodes; i++)
        sol->distances[i] = NOT_VISITED_MARKER;

    // setup frontier with the root node
    frontier->vertices[frontier->count++] = ROOT_NODE_ID;
    sol->distances[ROOT_NODE_ID] = 0;

    while (frontier->count != 0) {

#ifdef VERBOSE
        double start_time = CycleTimer::currentSeconds();
#endif

        vertex_set_clear(new_frontier);

        top_down_step(graph, frontier, new_frontier, sol->distances);

#ifdef VERBOSE
    double end_time = CycleTimer::currentSeconds();
    printf("frontier=%-10d %.4f sec\n", frontier->count, end_time - start_time);
#endif

        // swap pointers
        vertex_set* tmp = frontier;
        frontier = new_frontier;
        new_frontier = tmp;
    }
}

#define BU_BUF_SIZE 256

// Take one step of "bottom-up" BFS
void bottom_up_step(
    Graph g,
    vertex_set* frontier,
    vertex_set* new_frontier,
    int* distances)
{
    if (frontier->count <= 0) return;
    // Get current level (distance from root to current frontier)
    int curr_level = distances[frontier->vertices[0]];

    int* out = new_frontier->vertices;
    int* out_count = &new_frontier->count;

    std::vector<char> in_frontier(g->num_nodes, false);

    for (int i = 0; i < frontier->count; i++) {
        in_frontier[frontier->vertices[i]] = true;
    }

    #pragma omp parallel
    {
        // Fixed-size private buffer for each thread
        int buf[BU_BUF_SIZE];
        int nbuf = 0;

        #pragma omp for schedule(dynamic, 128) nowait
        for (int node = 0; node < g->num_nodes; node++){
            // Skip if visited
            if (distances[node] != NOT_VISITED_MARKER) continue;

            // Check incoming neighbors (or ancestor) of node to see if one is in the current frontier
            for (const Vertex* ancestor = incoming_begin(g, node); ancestor != incoming_end(g,node); ancestor++){
                // Check if the ancestor's distance equals to frontier's distance to root
                if (in_frontier[*ancestor]){
                    distances[node] = curr_level + 1;

                    // Add to buffer
                    buf[nbuf++] = node;

                    // Flush buffer when full
                    if (nbuf == BU_BUF_SIZE) {
                        int index = __sync_fetch_and_add(out_count, nbuf);

                        memcpy(out + index, buf, sizeof(int) * nbuf);

                        nbuf = 0;
                    }

                    break;
                }
            }
        }

        // Flush remaining vertices
        if (nbuf > 0){
            int index = __sync_fetch_and_add(out_count, nbuf);

            memcpy(out + index, buf, sizeof(int) * nbuf);
        }
    }
}

void bfs_bottom_up(Graph graph, solution* sol)
{
    vertex_set list1;
    vertex_set list2;
    vertex_set_init(&list1, graph->num_nodes);
    vertex_set_init(&list2, graph->num_nodes);

    vertex_set* frontier = &list1;
    vertex_set* new_frontier = &list2;

    // initialize all nodes to NOT_VISITED
    #pragma omp parallel for schedule(static)
    for (int i=0; i<graph->num_nodes; i++)
        sol->distances[i] = NOT_VISITED_MARKER;

    // setup frontier with the root node
    frontier->vertices[frontier->count++] = ROOT_NODE_ID;
    sol->distances[ROOT_NODE_ID] = 0;

    while (frontier->count != 0) {

#ifdef VERBOSE
        double start_time = CycleTimer::currentSeconds();
#endif

        vertex_set_clear(new_frontier);

        bottom_up_step(graph, frontier, new_frontier, sol->distances);

#ifdef VERBOSE
    double end_time = CycleTimer::currentSeconds();
    printf("frontier=%-10d %.4f sec\n", frontier->count, end_time - start_time);
#endif

        // swap pointers
        vertex_set* tmp = frontier;
        frontier = new_frontier;
        new_frontier = tmp;
    }
}

#define HYBRID_ALPHA 14
#define HYBRID_BETA 24

void bfs_hybrid(Graph graph, solution* sol)
{
    const int n = graph->num_nodes;
    const int m = graph->num_edges;
    const int* out_starts = graph->outgoing_starts;

    vertex_set list1;
    vertex_set list2;
    vertex_set_init(&list1, n);
    vertex_set_init(&list2, n);

    vertex_set* frontier = &list1;
    vertex_set* new_frontier = &list2;

    // initialize all nodes to NOT_VISITED
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
        sol->distances[i] = NOT_VISITED_MARKER;

    // setup frontier with the root node
    frontier->vertices[frontier->count++] = ROOT_NODE_ID;
    sol->distances[ROOT_NODE_ID] = 0;

    long long edges_unexplored = m;
    bool bottom_up = false;
    int prev_count = 0;

    while (frontier->count != 0) {

#ifdef VERBOSE
        double start_time = CycleTimer::currentSeconds();
#endif
        const int fcount = frontier->count;

        if (!bottom_up) {
            long long edges_frontier = 0;
            const int* fv = frontier->vertices;
            #pragma omp parallel for schedule(static) reduction(+:edges_frontier) if (fcount > 4096)
            for (int i = 0; i < fcount; i++) {
                int v = fv[i];
                int end = (v == n - 1) ? m : out_starts[v + 1];
                edges_frontier += end - out_starts[v];
            }
            if (edges_frontier > edges_unexplored / HYBRID_ALPHA && fcount >= prev_count)
                bottom_up = true;
            else
                edges_unexplored -= edges_frontier;
        } else if (fcount < n / HYBRID_BETA && fcount < prev_count) {
            bottom_up = false;
        }
        prev_count = fcount;

        vertex_set_clear(new_frontier);

        if (bottom_up) {
            bottom_up_step(graph, frontier, new_frontier, sol->distances);
        } else {
            top_down_step(graph, frontier, new_frontier, sol->distances);
        }

#ifdef VERBOSE
        double end_time = CycleTimer::currentSeconds();
        printf("%s frontier=%-10d %.4f sec\n", bottom_up ? "BU" : "TD",
               frontier->count, end_time - start_time);
#endif

        // swap pointers
        vertex_set* tmp = frontier;
        frontier = new_frontier;
        new_frontier = tmp;
    }

    free(list1.vertices);
    free(list2.vertices);
}
