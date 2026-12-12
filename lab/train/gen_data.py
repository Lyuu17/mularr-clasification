"""Generate a zero-leakage synthetic + hard-negative dataset for title-identity classification.

Strictly excludes every title/AKA appearing in cases.json, holdout.json, and eval_extended.json.
Produces entity-grouped train.jsonl and val.jsonl under lab/titles/local_data/train_data/.
"""
import json
import pathlib
import random
import re
import unicodedata

HERE = pathlib.Path(__file__).resolve().parent
TITLES_DIR = HERE.parent
OUT_DIR = TITLES_DIR / "local_data" / "train_data"

# Disjoint catalog of movies & series (zero overlap with cases.json, holdout.json, eval_extended.json)
MOVIES = [
    ("Pulp Fiction", 1994, ["Tiempos violentos"]),
    ("Fight Club", 1999, ["El club de la lucha", "El club de la pelea"]),
    ("Interstellar", 2014, ["Interestelar"]),
    ("Goodfellas", 1990, ["Uno de los nuestros", "Buenos muchachos"]),
    ("Schindler's List", 1993, ["La lista de Schindler"]),
    ("The Silence of the Lambs", 1991, ["El silencio de los corderos", "El silencio de los inocentes"]),
    ("Se7en", 1995, ["Seven", "Pecados capitales"]),
    ("Forrest Gump", 1994, []),
    ("Saving Private Ryan", 1998, ["Salvar al soldado Ryan", "Rescatando al soldado Ryan"]),
    ("The Green Mile", 1999, ["La milla verde", "Milagros inesperados"]),
    ("Life Is Beautiful", 1997, ["La vida es bella", "La vita è bella"]),
    ("City of God", 2002, ["Ciudad de Dios", "Cidade de Deus"]),
    ("The Pianist", 2002, ["El pianista"]),
    ("The Departed", 2006, ["Infiltrados", "Los infiltrados"]),
    ("Whiplash", 2014, ["Whiplash: Música y obsesión"]),
    ("The Prestige", 2006, ["El truco final", "El gran truco"]),
    ("Memento", 2000, ["Amnesia"]),
    ("Apocalypse Now", 1979, []),
    ("Jaws", 1975, ["Tiburón", "Tiburon"]),
    ("Jurassic Park", 1993, ["Parque Jurásico", "Parque Jurasico"]),
    ("E.T. the Extra-Terrestrial", 1982, ["E.T. el extraterrestre", "ET"]),
    ("Raiders of the Lost Ark", 1981, ["En busca del arca perdida", "Indiana Jones y los cazadores del arca perdida"]),
    ("Die Hard", 1988, ["La jungla de cristal", "Duro de matar"]),
    ("Die Hard 2", 1990, ["La jungla 2: Alerta roja", "Duro de matar 2"]),
    ("Rocky", 1976, []),
    ("Rocky II", 1979, ["Rocky 2"]),
    ("Rambo: First Blood", 1982, ["Acorralado", "Rambo"]),
    ("Predator", 1987, ["Depredador"]),
    ("RoboCop", 1987, ["Robocop"]),
    ("Scarface", 1983, ["El precio del poder", "Caracortada"]),
    ("Heat", 1995, ["Fuego contra fuego"]),
    ("Casino", 1995, []),
    ("Taxi Driver", 1976, []),
    ("Raging Bull", 1980, ["Toro salvaje"]),
    ("The Wolf of Wall Street", 2013, ["El lobo de Wall Street"]),
    ("Shutter Island", 2010, ["La isla siniestra"]),
    ("Django Unchained", 2012, ["Django desencadenado"]),
    ("Inglourious Basterds", 2009, ["Malditos bastardos", "Bastardos sin gloria"]),
    ("Kill Bill: Vol. 1", 2003, ["Kill Bill Volumen 1", "Kill Bill 1"]),
    ("Kill Bill: Vol. 2", 2004, ["Kill Bill Volumen 2", "Kill Bill 2"]),
    ("Reservoir Dogs", 1992, ["Perros de reserva"]),
    ("No Country for Old Men", 2007, ["No es país para viejos", "Sin lugar para los débiles"]),
    ("There Will Be Blood", 2007, ["Pozos de ambición", "Petróleo sangriento"]),
    ("The Big Lebowski", 1998, ["El gran Lebowski"]),
    ("Eternal Sunshine of the Spotless Mind", 2004, ["Olvídate de mí", "Eterno resplandor de una mente sin recuerdos"]),
    ("The Truman Show", 1998, ["El show de Truman"]),
    ("A Clockwork Orange", 1971, ["La naranja mecánica", "La naranja mecanica"]),
    ("Full Metal Jacket", 1987, ["La chaqueta metálica", "Nacido para matar"]),
    ("2001: A Space Odyssey", 1968, ["2001: Una odisea del espacio"]),
    ("The Shining", 1980, ["El resplandor"]),
    ("Pan's Labyrinth", 2006, ["El laberinto del fauno"]),
    ("Rec", 2007, ["[REC]"]),
    ("The Others", 2001, ["Los otros"]),
    ("The Orphanage", 2007, ["El orfanato"]),
    ("Thesis", 1996, ["Tesis"]),
    ("Open Your Eyes", 1997, ["Abre los ojos"]),
    ("Talk to Her", 2002, ["Hable con ella"]),
    ("All About My Mother", 1999, ["Todo sobre mi madre"]),
    ("Volver", 2006, []),
    ("Cell 211", 2009, ["Celda 211"]),
    ("Marshland", 2014, ["La isla mínima", "La isla minima"]),
    ("The Beasts", 2022, ["As bestas"]),
    ("Society of the Snow", 2023, ["La sociedad de la nieve"]),
    ("Drive", 2011, []),
    ("Her", 2013, ["Ella"]),
    ("Up", 2009, ["Up: Una aventura de altura"]),
    ("Wall-E", 2008, ["WALL·E", "Walle"]),
    ("Finding Nemo", 2003, ["Buscando a Nemo"]),
    ("Monsters, Inc.", 2001, ["Monstruos S.A.", "Monsters Inc"]),
    ("The Incredibles", 2004, ["Los increíbles", "Los increibles"]),
    ("Ratatouille", 2007, []),
    ("Inside Out", 2015, ["Del revés", "Intensamente"]),
    ("Inside Out 2", 2024, ["Del revés 2", "Intensamente 2"]),
    ("Shrek", 2001, []),
    ("Shrek 2", 2004, []),
    ("Shrek the Third", 2007, ["Shrek Tercero", "Shrek 3"]),
    ("Shrek Forever After", 2010, ["Shrek Felices para siempre", "Shrek 4"]),
    ("Kung Fu Panda", 2008, []),
    ("Kung Fu Panda 2", 2011, []),
    ("Kung Fu Panda 3", 2016, []),
    ("Kung Fu Panda 4", 2024, []),
    ("Ice Age", 2002, ["La edad de hielo"]),
    ("Ice Age 2: The Meltdown", 2006, ["La edad de hielo 2", "Ice Age 2"]),
    ("Ice Age 3: Dawn of the Dinosaurs", 2009, ["La edad de hielo 3", "Ice Age 3"]),
    ("Ice Age 4: Continental Drift", 2012, ["La edad de hielo 4", "Ice Age 4"]),
    ("Despicable Me", 2010, ["Gru, mi villano favorito"]),
    ("Despicable Me 2", 2013, ["Gru 2, mi villano favorito"]),
    ("Despicable Me 3", 2017, ["Gru 3, mi villano favorito"]),
    ("Despicable Me 4", 2024, ["Gru 4, mi villano favorito"]),
    ("Rocky III", 1982, ["Rocky 3"]),
    ("Rocky IV", 1985, ["Rocky 4"]),
    ("Die Hard with a Vengeance", 1995, ["Jungla de cristal: La venganza", "Die Hard 3", "La jungla 3"]),
    ("Live Free or Die Hard", 2007, ["La jungla 4.0", "Die Hard 4"]),
    ("Howl's Moving Castle", 2004, ["El castillo ambulante", "El increíble castillo vagabundo"]),
    ("Princess Mononoke", 1997, ["La princesa Mononoke", "Mononoke Hime"]),
    ("My Neighbor Totoro", 1988, ["Mi vecino Totoro", "Tonari no Totoro"]),
    ("Akira", 1988, []),
    ("Ghost in the Shell", 1995, ["Kôkaku Kidôtai"]),
    ("Your Name.", 2016, ["Your Name", "Kimi no Na wa"]),
    ("The Lord of the Rings: The Fellowship of the Ring", 2001, ["El señor de los anillos: La comunidad del anillo"]),
    ("The Lord of the Rings: The Two Towers", 2002, ["El señor de los anillos: Las dos torres"]),
    ("The Lord of the Rings: The Return of the King", 2003, ["El señor de los anillos: El retorno del rey"]),
    ("Harry Potter and the Philosopher's Stone", 2001, ["Harry Potter y la piedra filosofal", "Harry Potter 1"]),
    ("Harry Potter and the Chamber of Secrets", 2002, ["Harry Potter y la cámara secreta", "Harry Potter 2"]),
    ("Harry Potter and the Prisoner of Azkaban", 2004, ["Harry Potter y el prisionero de Azkaban", "Harry Potter 3"]),
    ("Star Wars: Episode IV - A New Hope", 1977, ["La guerra de las galaxias", "Star Wars Episodio IV Una nueva esperanza"]),
    ("The Empire Strikes Back", 1980, ["El imperio contraataca", "Star Wars Episodio V"]),
    ("Return of the Jedi", 1983, ["El retorno del Jedi", "Star Wars Episodio VI"]),
    ("Rogue One: A Star Wars Story", 2016, ["Rogue One: Una historia de Star Wars", "Rogue One"]),
    ("The Dark Knight", 2008, ["El caballero oscuro", "Batman el caballero de la noche"]),
    ("The Dark Knight Rises", 2012, ["El caballero oscuro: La leyenda renace"]),
    ("Joker", 2019, ["Guasón"]),
    ("Iron Man", 2008, []),
    ("Iron Man 2", 2010, []),
    ("The Avengers", 2012, ["Los vengadores"]),
    ("Avengers: Endgame", 2019, ["Vengadores: Endgame"]),
    ("Guardians of the Galaxy", 2014, ["Guardianes de la galaxia"]),
    ("Deadpool", 2016, []),
    ("Deadpool 2", 2018, []),
    ("Logan", 2017, []),
    ("Arrival", 2016, ["La llegada"]),
    ("Sicario", 2015, ["Tierra de nadie"]),
    ("Prisoners", 2013, ["Prisioneros"]),
    ("Ex Machina", 2014, []),
    ("Annihilation", 2018, ["Aniquilación", "Aniquilacion"]),
    ("Everything Everywhere All at Once", 2022, ["Todo a la vez en todas partes", "Todo en todas partes al mismo tiempo"]),
    ("Poor Things", 2023, ["Pobres criaturas"]),
    ("Anatomy of a Fall", 2023, ["Anatomía de una caída", "Anatomie d'une chute"]),
    ("The Zone of Interest", 2023, ["La zona de interés", "La zona de interes"]),
    ("Roma", 2018, []),
    ("Amélie", 2001, ["Amelie", "El fabuloso destino de Amélie Poulain"]),
    ("The Intouchables", 2011, ["Intocable", "Amigos intocables"]),
    ("Train to Busan", 2016, ["Tren a Busan", "Estación Zombie"]),
    ("Memories of Murder", 2003, ["Crónica de un asesino en serie"]),
    ("The Handmaiden", 2016, ["La doncella", "Ah-ga-ssi"]),
    ("Decision to Leave", 2022, []),
    ("King Kong", 2005, []),
    ("The Fly", 1986, ["La mosca"]),
    ("The Mummy", 1999, ["La momia"]),
    ("Ocean's Eleven", 2001, ["Oceans Eleven", "La gran estafa"]),
    ("True Grit", 2010, ["Valor de ley"]),
    ("A Star Is Born", 2018, ["Ha nacido una estrella", "Nace una estrella"]),
    ("Little Women", 2019, ["Mujercitas"]),
    ("Nosferatu", 2024, []),
    ("The Crow", 1994, ["El cuervo"]),
    ("Evil Dead", 2013, ["Posesión infernal", "Posesion infernal"]),
    ("Halloween", 1978, ["La noche de Halloween"]),
    ("Scream", 1996, ["Scream: Vigila quién llama"]),
    ("The Ring", 2002, ["La señal", "El aro"]),
    ("Hereditary", 2018, ["El legado del diablo"]),
    ("Midsommar", 2019, []),
    ("Get Out", 2017, ["Déjame salir", "¡Huye!"]),
    ("Us", 2019, ["Nosotros"]),
    ("Nope", 2022, ["¡Nop!"]),
    ("1917", 2019, []),
    ("300", 2006, []),
    ("2012", 2009, []),
    ("Gravity", 2013, []),
    ("The Martian", 2015, ["Marte", "Misión rescate"]),
    ("Avatar", 2009, []),
    ("Avatar: The Way of Water", 2022, ["Avatar: El sentido del agua", "Avatar 2"]),
    ("Titanic", 1997, []),
    ("Top Gun", 1986, ["Ídolos del aire"]),
    ("Top Gun: Maverick", 2022, ["Top Gun 2"]),
    ("Mission: Impossible", 1996, ["Misión imposible"]),
    ("Mission: Impossible - Dead Reckoning", 2023, ["Misión imposible: Sentencia mortal"]),
    ("The Bourne Identity", 2002, ["El caso Bourne", "Identidad desconocida"]),
    ("Casino Royale", 2006, ["007: Casino Royale"]),
    ("Skyfall", 2012, ["007: Skyfall"]),
    ("Knives Out", 2019, ["Puñales por la espalda", "Entre navajas y secretos"]),
    ("Glass Onion", 2022, ["Puñales por la espalda: El misterio de Glass Onion"]),
    ("The Grand Budapest Hotel", 2014, ["El gran hotel Budapest"]),
    ("Fantastic Mr. Fox", 2009, ["Fantástico Sr. Fox"]),
    ("Jojo Rabbit", 2019, []),
    ("Three Billboards Outside Ebbing, Missouri", 2017, ["Tres anuncios en las afueras"]),
    ("The Banshees of Inisherin", 2022, ["Almas en pena de Inisherin"]),
]

SERIES = [
    ("The Sopranos", 1999, ["Los Soprano"]),
    ("The Wire", 2002, ["Bajo escucha"]),
    ("Chernobyl", 2019, []),
    ("Band of Brothers", 2001, ["Hermanos de sangre"]),
    ("True Detective", 2014, []),
    ("Twin Peaks", 1990, []),
    ("Stranger Things", 2016, []),
    ("Better Call Saul", 2015, []),
    ("Peaky Blinders", 2013, []),
    ("Black Mirror", 2011, []),
    ("Sherlock", 2010, []),
    ("Westworld", 2016, []),
    ("Mr. Robot", 2015, ["Mr Robot"]),
    ("Mindhunter", 2017, []),
    ("Ozark", 2017, []),
    ("Oz", 1997, []),
    ("The Bear", 2022, []),
    ("The White Lotus", 2021, []),
    ("Ted Lasso", 2020, []),
    ("Arcane", 2021, ["Arcane: League of Legends"]),
    ("Squid Game", 2021, ["El juego del calamar"]),
    ("Alice in Borderland", 2020, []),
    ("All of Us Are Dead", 2022, ["Estamos muertos"]),
    ("Attack on Titan", 2013, ["Ataque a los titanes", "Shingeki no Kyojin"]),
    ("Death Note", 2006, []),
    ("Fullmetal Alchemist: Brotherhood", 2009, ["Fullmetal Alchemist Brotherhood"]),
    ("Cowboy Bebop", 1998, []),
    ("Neon Genesis Evangelion", 1995, ["Evangelion"]),
    ("One Piece", 1999, []),
    ("Dragon Ball Z", 1989, ["Bola de Dragón Z", "Bola de Dragon Z"]),
    ("Naruto", 2002, []),
    ("Naruto Shippuden", 2007, []),
    ("Demon Slayer", 2019, ["Guardianes de la noche", "Kimetsu no Yaiba"]),
    ("Jujutsu Kaisen", 2020, []),
    ("Chainsaw Man", 2022, []),
    ("Vinland Saga", 2019, []),
    ("The Crown", 2016, []),
    ("Downton Abbey", 2010, []),
    ("Mad Men", 2007, []),
    ("Boardwalk Empire", 2010, []),
    ("Six Feet Under", 2001, ["A dos metros bajo tierra"]),
    ("The Leftovers", 2014, []),
    ("Watchmen", 2019, []),
    ("The Expanse", 2015, []),
    ("For All Mankind", 2019, ["Para toda la humanidad"]),
    ("Foundation", 2021, ["Fundación", "Fundacion"]),
    ("Silo", 2023, []),
    ("3 Body Problem", 2024, ["El problema de los 3 cuerpos"]),
    ("Doctor Who", 2005, []),
    ("Supernatural", 2005, ["Sobrenatural"]),
    ("Prison Break", 2005, []),
    ("24", 2001, []),
    ("Homeland", 2011, []),
    ("The Americans", 2013, []),
    ("Slow Horses", 2022, []),
    ("Fleabag", 2016, []),
    ("Seinfeld", 1989, []),
    ("How I Met Your Mother", 2005, ["Cómo conocí a vuestra madre", "Como conoci a vuestra madre"]),
    ("The Big Bang Theory", 2007, ["Big Bang"]),
    ("Modern Family", 2009, []),
    ("Brooklyn Nine-Nine", 2013, ["Brooklyn 99"]),
    ("Parks and Recreation", 2009, []),
    ("Community", 2009, []),
    ("Arrested Development", 2003, []),
    ("It's Always Sunny in Philadelphia", 2005, ["Colgados en Filadelfia"]),
    ("South Park", 1997, []),
    ("Futurama", 1999, []),
    ("Rick and Morty", 2013, ["Rick y Morty"]),
    ("BoJack Horseman", 2014, []),
    ("Gravity Falls", 2012, []),
    ("Avatar: The Last Airbender", 2005, ["Avatar: La leyenda de Aang"]),
    ("The Ministry of Time", 2015, ["El Ministerio del Tiempo"]),
    ("Locked Up", 2015, ["Vis a vis"]),
    ("Elite", 2018, ["Élite"]),
    ("Cable Girls", 2017, ["Las chicas del cable"]),
    ("Patria", 2020, []),
    ("Riot Police", 2020, ["Antidisturbios"]),
    ("The Mess You Leave Behind", 2020, ["El desorden que dejas"]),
    ("La que se avecina", 2007, []),
    ("Los Serrano", 2003, []),
    ("Física o química", 2008, ["Fisica o quimica"]),
    ("El Internado", 2007, []),
    ("Águila Roja", 2009, ["Aguila Roja"]),
    ("Isabel", 2012, []),
    ("Merlí", 2015, ["Merli"]),
    ("Plats Bruts", 1999, []),
    ("The 100", 2014, ["Los 100"]),
    ("Yellowjackets", 2021, []),
    ("From", 2022, []),
    ("Evil", 2019, []),
    ("Hannibal", 2013, []),
    ("Bates Motel", 2013, []),
    ("The Haunting of Hill House", 2018, ["La maldición de Hill House"]),
    ("Midnight Mass", 2021, ["Misa de medianoche"]),
    ("Wednesday", 2022, ["Miércoles", "Miercoles", "Merlina"]),
    ("Bridgerton", 2020, ["Los Bridgerton"]),
    ("Cobra Kai", 2018, []),
    ("Reacher", 2022, []),
    ("Jack Ryan", 2018, ["Tom Clancy's Jack Ryan"]),
    ("The Witcher", 2019, []),
    ("The Rings of Power", 2022, ["El señor de los anillos: Los anillos de poder", "Los anillos de poder"]),
    ("Ahsoka", 2023, ["Star Wars: Ahsoka"]),
    ("Obi-Wan Kenobi", 2022, ["Star Wars: Obi-Wan Kenobi"]),
    ("Loki", 2021, []),
    ("WandaVision", 2021, ["Bruja Escarlata y Visión"]),
    ("Daredevil", 2015, []),
    ("The Punisher", 2017, []),
    ("Invincible", 2021, ["Invencible"]),
    ("X-Men '97", 2024, ["X-Men 97"]),
    ("Bluey", 2018, []),
]

# Hand-crafted domain-specific hard negative pairs: (wanted_title, wrong_release_base, wrong_year_or_None)
CURATED_HARD_NEGS = [
    ("Rocky", "Rocky II", 1979), ("Rocky", "Rocky III", 1982), ("Rocky", "Rocky Balboa", 2006), ("Rocky", "Creed", 2015),
    ("Rocky II", "Rocky", 1976), ("Rocky II", "Rocky III", 1982),
    ("Die Hard", "La Jungla 2 Alerta Roja", 1990), ("Die Hard", "Jungla de Cristal La Venganza", 1995),
    ("Die Hard 2", "La Jungla de Cristal", 1988), ("Die Hard 2", "Die Hard With a Vengeance", 1995),
    ("Kill Bill: Vol. 1", "Kill Bill Vol 2", 2004), ("Kill Bill: Vol. 2", "Kill Bill Vol 1", 2003),
    ("Shrek", "Shrek 2", 2004), ("Shrek", "Shrek Tercero", 2007), ("Shrek", "El Gato con Botas", 2011),
    ("Shrek 2", "Shrek", 2001), ("Shrek 2", "Shrek 3", 2007),
    ("Inside Out", "Del Reves 2", 2024), ("Inside Out 2", "Del Reves", 2015),
    ("Iron Man", "Iron Man 2", 2010), ("Iron Man", "Iron Man 3", 2013),
    ("Iron Man 2", "Iron Man", 2008), ("Iron Man 2", "Iron Man 3", 2013),
    ("Deadpool", "Deadpool 2", 2018), ("Deadpool", "Deadpool y Lobezno", 2024),
    ("Deadpool 2", "Deadpool", 2016),
    ("Avatar", "Avatar El Sentido del Agua", 2022), ("Avatar", "Avatar La Leyenda de Aang 1x01", None),
    ("Avatar: The Way of Water", "Avatar", 2009),
    ("Top Gun", "Top Gun Maverick", 2022), ("Top Gun: Maverick", "Top Gun", 1986),
    ("The Avengers", "Vengadores La Era de Ultron", 2015), ("The Avengers", "Vengadores Infinity War", 2018),
    ("Avengers: Endgame", "Vengadores Infinity War", 2018), ("Avengers: Endgame", "Los Vengadores", 2012),
    ("The Dark Knight", "Batman Begins", 2005), ("The Dark Knight", "El Caballero Oscuro La Leyenda Renace", 2012),
    ("The Dark Knight Rises", "El Caballero Oscuro", 2008),
    ("Scarface", "Scarface El Terror del Hampa", 1932),
    ("King Kong", "King Kong", 1933), ("King Kong", "King Kong", 1976), ("King Kong", "Kong La Isla Calavera", 2017),
    ("The Mummy", "La Momia", 2017), ("The Mummy", "El Regreso de la Momia", 2001), ("The Mummy", "La Momia", 1932),
    ("RoboCop", "RoboCop", 2014), ("RoboCop", "RoboCop 2", 1990),
    ("The Fly", "La Mosca", 1958), ("The Fly", "La Mosca 2", 1989),
    ("The Crow", "El Cuervo", 2024), ("The Crow", "El Cuervo Ciudad de Angeles", 1996),
    ("Halloween", "Halloween", 2007), ("Halloween", "Halloween", 2018), ("Halloween", "Halloween II", 1981),
    ("Scream", "Scream 2", 1997), ("Scream", "Scream", 2022), ("Scream", "Scream VI", 2023),
    ("Evil Dead", "Posesion Infernal", 1981), ("Evil Dead", "Posesion Infernal El Despertar", 2023),
    ("Nosferatu", "Nosferatu", 1922), ("Nosferatu", "Nosferatu Vampiro de la Noche", 1979),
    ("True Grit", "Valor de Ley", 1969),
    ("Little Women", "Mujercitas", 1994), ("Little Women", "Mujercitas", 1949),
    ("A Star Is Born", "Ha Nacido una Estrella", 1954), ("A Star Is Born", "Ha Nacido una Estrella", 1976),
    ("Ocean's Eleven", "Oceans Twelve", 2004), ("Ocean's Eleven", "La Cuadrilla de los Once", 1960), ("Ocean's Eleven", "Oceans 8", 2018),
    ("Drive", "Mulholland Drive", 2001), ("Drive", "Drive My Car", 2021), ("Drive", "Baby Driver", 2017),
    ("Her", "Hereditary", 2018), ("Her", "Heroes 1x01", None),
    ("Up", "Up in the Air", 2009), ("Up", "Step Up", 2006),
    ("Heat", "The Heat Cuerpos Especiales", 2013), ("Heat", "Dead Heat", 1988),
    ("Roma", "Roma Ciudad Abierta", 1945), ("Roma", "Vacaciones en Roma", 1953), ("Roma", "Roma 1x01", None),
    ("Us", "The Last of Us 1x01", None), ("Us", "This Is Us 1x01", None),
    ("Jaws", "Tiburon 2", 1978), ("Jaws", "Tiburon 3", 1983),
    ("Jurassic Park", "El Mundo Perdido Jurassic Park", 1997), ("Jurassic Park", "Jurassic World", 2015),
    ("Predator", "Predator 2", 1990), ("Predator", "Alien vs Predator", 2004), ("Predator", "Prey", 2022),
    ("Finding Nemo", "Buscando a Dory", 2016),
    ("The Incredibles", "Los Increibles 2", 2018),
    ("Monsters, Inc.", "Monstruos University", 2013),
    ("Rec", "REC 2", 2009), ("Rec", "REC 3 Genesis", 2012), ("Rec", "Quarantine", 2008),
    ("The Ring", "The Ring 2", 2005), ("The Ring", "Ringu", 1998), ("The Ring", "El Señor de los Anillos", 2001),
    ("Knives Out", "Glass Onion Puñales por la Espalda", 2022),
    ("Glass Onion", "Puñales por la Espalda", 2019),
    ("The Lord of the Rings: The Fellowship of the Ring", "El Señor de los Anillos Las Dos Torres", 2002),
    ("The Lord of the Rings: The Two Towers", "El Señor de los Anillos El Retorno del Rey", 2003),
    ("The Lord of the Rings: The Return of the King", "El Señor de los Anillos La Comunidad del Anillo", 2001),
    ("Harry Potter and the Philosopher's Stone", "Harry Potter y la Camara Secreta", 2002),
    ("Harry Potter and the Chamber of Secrets", "Harry Potter y el Prisionero de Azkaban", 2004),
    ("Harry Potter and the Prisoner of Azkaban", "Harry Potter y el Caliz de Fuego", 2005),
    ("Chernobyl", "Chernobyl Diaries", 2012), ("Chernobyl", "Chernobyl 1986", 2021),
    ("Oz", "Ozark 1x01", None), ("Oz", "El Mago de Oz", 1939),
    ("Ozark", "Oz 1x01", None),
    ("Westworld", "Westworld Almas de Metal", 1973),
    ("Watchmen", "Watchmen", 2009),
    ("Twin Peaks", "Twin Peaks Fuego Camina Conmigo", 1992),
    ("The Sopranos", "Santos Criminales Many Saints of Newark", 2021),
    ("South Park", "South Park Mas Grande Mas Largo y Sin Cortes", 1999),
    ("Naruto", "Naruto Shippuden 1x01", None), ("Naruto", "Boruto Naruto Next Generations 1x01", None),
    ("Naruto Shippuden", "Naruto 1x01", None),
    ("Dragon Ball Z", "Dragon Ball Super 1x01", None), ("Dragon Ball Z", "Dragon Ball GT 1x01", None),
    ("Fullmetal Alchemist: Brotherhood", "Fullmetal Alchemist 1x01", 2003),
    ("Cowboy Bebop", "Cowboy Bebop Live Action 1x01", 2021), ("Cowboy Bebop", "Cowboy Bebop La Pelicula", 2001),
    ("One Piece", "One Piece Live Action 1x01", 2023), ("One Piece", "One Piece Film Red", 2022),
    ("Avatar: The Last Airbender", "La Leyenda de Korra 1x01", None), ("Avatar: The Last Airbender", "Avatar", 2009),
    ("El Internado", "El Internado Las Cumbres 1x01", 2021),
    ("Merlí", "Merli Sapere Aude 1x01", 2019),
    ("Locked Up", "Vis a Vis El Oasis 1x01", 2020),
    ("Doctor Who", "Doctor Who", 1963), ("Doctor Who", "Torchwood 1x01", None),
    ("The Witcher", "The Witcher El Origen de la Sangre 1x01", None), ("The Witcher", "The Witcher 3 Wild Hunt PC", None),
    ("The Bear", "The Bear El Oso", 1988),
    ("From", "From Dusk Till Dawn", 1996), ("From", "From Russia with Love", 1963),
    ("Evil", "Resident Evil", 2002), ("Evil", "Evil Dead", 2013),
    ("Hannibal", "Hannibal El Origen del Mal", 2007), ("Hannibal", "Hannibal", 2001),
    ("Daredevil", "Daredevil", 2003), ("Daredevil", "Daredevil Born Again 1x01", 2025),
    ("Silo", "Silo", 2019),
    ("Foundation", "Foundation Documentary", 2015),
    ("Squid Game", "El Juego del Calamar El Desafio 1x01", 2023),
]

EP_NAMES_ES = [
    "Piloto", "El comienzo", "El comienzo (Parte 1)", "El comienzo (Parte 2)",
    "La verdad", "Sin salida", "El regreso", "Sombras", "La caida",
    "El ultimo dia", "Secretos", "Venganza", "Fuego y sangre", "Noche oscura",
]
EP_NAMES_EN = [
    "Pilot", "The Beginning", "Endgame", "No Way Out", "Shadows", "Reckoning",
    "Aftermath", "Homecoming", "Fallen", "The Last Stand",
]
QUAL_TAGS = [
    "[BluRay 1080p]", "[MicroHD 1080p]", "[BDRip 1080p]", "[BDRemux 2160p]",
    "[WEB-DL 1080p]", "[WEB-DL 720p]", "[HDTV 720p]", "[HDTV]", "[DVDRip]",
    "[4K UHD]", "[1080p]", "[720p]", "[TS-Screener]", "",
]
LANG_TAGS = [
    "[Castellano]", "[Español Castellano]", "[Castellano AC3 5.1]", "[Dual]",
    "[Dual+Subs]", "[ESP-ENG]", "[Castellano-Ingles]", "[VOSE]", "[Latino]",
    "[Español Latino]", "[ESP]", "[Multi-Subs]", "[Spa-Cat-Eng]", "(Spanish.English.Subs)", "",
]
GROUPS = ["", " [DivXTotal]", " [EstrenosDivX]", " [EliteTorrent]", " [GrupoTS]", " (hispashare.org)", " x264", " x265"]
VIDEO_EXTS = [".mkv", ".avi", ".mp4", ".mkv", ".mkv", ""]
FAKE_EXTS = [".rar", ".zip", ".exe", ".scr", ".iso"]

EDITIONS = [
    "", "", "", "", "",  # most releases have no edition tag
    "Extended", "Extended Cut", "Director's Cut", "Final Cut", "Unrated",
    "Remastered", "Version Extendida", "Edicion Extendida", "Edicion Especial",
    "Montaje Internacional", "Montaje del Director", "La versión de trabajo",
    "Final Cinematografico", "Final Alternativo", "3D SBS", "IMAX", "4K Remasterizada",
]
TORZNAB_PREFIXES = [
    "[kad emule-qt.org] ",
    "[kad emule-qt.org] ",
    "[kad emule-qt.org] ",
    "[torrent emule-qt.org] ",
    "[torrent emule-qt.org] ",
    "[usenet emule-qt.org] ",
    "[torrent emule-qt.org] www.Torrenting.com - ",
    "[torrent emule-qt.org] www.UIndex.org - ",
    "(DivX - ITA) - ",
    "[DivX - ITA] ",
    "[Film- Ita] ",
    "[Serie TV] ",
    "[HDTeam] ",
    "[www.hispashare.org] ",
    "x ",
]
DIRECTORS = [
    "Ridley Scott", "Christopher Nolan", "Denis Villeneuve", "Martin Scorsese",
    "Quentin Tarantino", "Steven Spielberg", "Guillermo del Toro", "Matt Reeves",
    "David Fincher", "Bong Joon-ho", "Hayao Miyazaki", "Pedro Almodovar",
]
NOISY_FOREIGN_AKAS = [
    "Zárení", "I lampsi", "Derakhshesh", "Porlash", "Moliaveidis",
    "Sreka", "Hum Hain Lajawaab", "O Conde", "Pułapka", "Zateryannyy mir",
]
STUDIO_PREFIXES = ["Marvel's ", "Marvels.", "Disney's ", "HBO's ", "Netflix ", "BBC "]
EXTRA_SUFFIXES = [
    "2", "II", "3", "III", "Parte 2", "Capitulo 2", "Reloaded", "Returns",
    "Origins", "El Regreso", "La Venganza", "Files", "Chronicles", "Diaries",
    "Mexico", "Corea", "UK", "Next Generation", "Legacy", "Resurrection",
    "El Anime", "Kai", "Super", "Fuego y ceniza",
]
NON_MEDIA_SUFFIXES = [
    "La Pelicula", "The Movie", "The Reunion", "Making Of", "Documental",
    "Extra Making Of", "EXTRA Behind the Scenes", "EXTRA Visiones",
    "Trailer", "Teaser", "Featurette", "Bonus Disc", "Deleted Scenes",
    "movie 2", "Especial Navidad", "BSO Soundtrack",
    "OST", "PS5 [PKG]", "PC Game [Multi]",
]
WORD_SWAPS = [
    "Shaun", "Night", "Day", "Land", "House", "World", "Edge", "Shadow",
    "Blood", "Iron", "Dark", "Final", "Last", "Secret", "Broken", "Silent",
]


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def norm_key(s):
    return re.sub(r"[^a-z0-9]+", " ", strip_accents(s).lower()).strip()


def invert_article(title):
    for art in ("The ", "El ", "La ", "Los ", "Las ", "A ", "An ", "Un ", "Una "):
        if title.startswith(art):
            return f"{title[len(art):]}, {art.strip()}"
    return title


def mangle_title(title, rng):
    t = title
    if rng.random() < 0.35:
        t = strip_accents(t)
    if rng.random() < 0.25:
        t = re.sub(r"[:'\"!?.,]", "", t)
    elif ":" in t and rng.random() < 0.35:
        # Real eD2k uploads often replace ":" with "." (e.g. "It. Bienvenidos a Derry")
        t = t.replace(":", ".")
    if rng.random() < 0.12:
        t = invert_article(t)
    if rng.random() < 0.15:
        t = t.upper()
    elif rng.random() < 0.15:
        t = t.lower()
    return re.sub(r"\s+", " ", t).strip()


def render_movie_release(title_str, year, rng, fake=False):
    ext = rng.choice(FAKE_EXTS) if fake else rng.choice(VIDEO_EXTS)
    ed = rng.choice(EDITIONS)
    r_style = rng.random()
    if r_style < 0.10 and not fake:  # minimal real eD2k style: "Avatar (Esp).avi", "Avatar (2009).mkv", "Avatar.mkv"
        choice = rng.randrange(3)
        if choice == 0:
            return f"{title_str} ({rng.choice(['Esp', 'Castellano', 'Dual', 'VOSE'])}){ext or '.avi'}"
        if choice == 1 and year:
            return f"{title_str} ({year}){ext or '.mkv'}"
        return f"{title_str}{ext or '.mkv'}"
    if r_style < 0.24 and not fake:  # Space-separated modern torrent / MIRCrew / Wrm / genre-paren / director-prefixed
        sub = rng.randrange(6)
        yr_s = str(year) if year else "2020"
        if sub == 0:
            tech = rng.choice([
                "HYBRID BluRay 1080p DTS-HD MA TrueHD 7.1 Atmos x264-MgB",
                "HYBRiD 2160p UHD HDR10+ BluRay AV1 Opus MULTi-GRP",
                "Bdrip a720P x264 Ac3-Siluhd",
                "1080p BluRay x265 HEVC 10bit AAC 7.1",
                "BRRip x264-LAMA",
                "720p BluRay-LAMA",
            ])
            return f"{title_str} {yr_s} {tech}{rng.choice(['.mkv', '.mp4', ''])}"
        if sub == 1:
            it_tag = rng.choice([
                f"({yr_s}) AC3 5.1 ITA.ENG 1080p H265 sub ita.eng Sp33dy94-MIRCrew.mkv",
                f"{yr_s} Ita Webrip Ac3 x264-Wrm.mkv",
                f"{yr_s} Italian Md 1080P Hdts x264-Wrs.mkv",
                f"({yr_s}) Bluray-1080p h265 AC3[IT+EN] [IT+EN].mkv",
                f"({yr_s}) (AC3 BRrip da 1080p by MAPIEL) {rng.choice(['1a parte', '2a parte'])}.avi",
            ])
            return f"{title_str} {it_tag}"
        if sub == 2:
            d = rng.choice(DIRECTORS)
            if rng.random() < 0.5:
                ddot = d.replace(" ", ".")
                tdot = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(title_str)).strip(".")
                ed_p = f".({ed.replace(' ', '.')})" if ed else ""
                return f"({ddot}).({yr_s}).{tdot}{ed_p}.(V.O.S.E.).BDrip.1080p.HEVC.10b-AC3.mkv"
            return f"{d} - {title_str} ({yr_s}) Spanish-English-Subs BDRip-1080p-AVC-AC3.mkv"
        if sub == 3:
            return f"{yr_s} - {title_str} {rng.choice(['- ita.avi', 'Bdrip Dvxa (1080P x264)(Dual Español Ingles Sub).mkv', '1080p.mkv'])}"
        if sub == 4:
            genre = rng.choice(["Comedia-Fantasia", "Accion-SciFi", "Drama-Thriller", "Terror"])
            return f"{title_str} ({yr_s} {genre}){ext or '.mkv'}"
        num = rng.randint(1, 65)
        tdot = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(title_str)).strip(".")
        return f"{num:02d}.{tdot}.{yr_s}.ITA-ENG.BDRip.720p.x264-kaspy.mkv"
    if r_style < 0.52:  # dotted scene style (with optional edition right after title!)
        dots = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(title_str)).strip(".")
        ed_dot = f".{re.sub(r'[^A-Za-z0-9]+', '.', ed).strip('.')}" if ed else ""
        yr = f".{year}" if (year and rng.random() < 0.85) else ""
        q = rng.choice(["1080p.BluRay.x264", "2160p.UHD.BluRay.x265", "720p.WEB-DL.H264", "1080p.WEBRip.x265", "4K.HDR.2160p.x265", "1080p.BluRay.x264-GECKOS"])
        lang = rng.choice(["", ".SPANISH", ".LATINO", ".MULTI", ".KOREAN", ".JAPANESE", ".FRENCH", ".TRUEFRENCH", ".ITALIAN", ".ITA.ENG"])
        if rng.random() < 0.5:
            return f"{dots}{ed_dot}{yr}{lang}.{q}{ext}"
        return f"{dots}{ed_dot}{yr}.{q}{lang}{ext}"
    ed_sp = f" {ed}" if ed else ""
    yr = f" ({year})" if (year and rng.random() < 0.72) else (f" {year}" if (year and rng.random() < 0.5) else "")
    q = rng.choice(QUAL_TAGS)
    lang = rng.choice(LANG_TAGS)
    grp = rng.choice(GROUPS)
    sep = " " if (q or lang) else ""
    return f"{title_str}{ed_sp}{yr}{sep}{q}{lang}{grp}{ext}".strip()


def render_series_release(title_str, s, e, year, rng, fake=False):
    ext = rng.choice(FAKE_EXTS) if fake else rng.choice(VIDEO_EXTS)
    style = rng.randrange(11)
    # Series filenames often carry the season's air year (premiere + s - 1 .. +4; never blur 10+ yr reboots!)
    if year and s >= 2 and rng.random() < 0.55:
        air_yr = min(2025, year + s - 1 + rng.randint(0, 4))
    else:
        air_yr = year
    yr = f" ({air_yr})" if (air_yr and rng.random() < 0.42) else ""
    q = rng.choice(QUAL_TAGS)
    lang = rng.choice(LANG_TAGS)
    if style == 0:  # dotted scene SxxExx or Hispashare dotted NxNN
        dots = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(title_str)).strip(".")
        if rng.random() < 0.12:
            dots = f"{dots}.US"
        if rng.random() < 0.55:
            ep_t = re.sub(r"\s+", ".", rng.choice(EP_NAMES_ES))
            dyr = f".({air_yr})" if (air_yr and rng.random() < 0.65) else ""
            dash = ".-." if rng.random() < 0.55 else "."
            x_char = "X" if rng.random() < 0.25 else "x"
            if rng.random() < 0.25 and air_yr:
                return f"{dots}.{s}{x_char}{e:02d}-{e+2:02d}.{ep_t}.({air_yr}).(Spanish.English.Subs).BDRip.1080p.x264-AC3.by.uploader{ext or '.mkv'}"
            return f"{dots}{dyr}.{s}{x_char}{e:02d}{dash}{ep_t}.(Spanish.English.Subs).WEB-DL.1080p.x264-EAC3.by.uploader{ext or '.mkv'}"
        ep_t = f".{rng.choice(EP_NAMES_EN).replace(' ', '.')}" if rng.random() < 0.3 else ""
        res = rng.choice(["1080p.WEB-DL.x264", "720p.WEB.h264", "2160p.AMZN.WEB-DL", "1080p.BluRay.x265", "720p.DSNP.WEB-DL.MULTi.DDP5.1.H.264-GRP"])
        return f"{dots}{'.' + str(air_yr) if (air_yr and rng.random() < 0.2) else ''}.S{s:02d}E{e:02d}{ep_t}.{res}{ext}"
    elif style == 1:  # Spanish/English NxNN + optional episode title (with or without dash)
        if rng.random() < 0.55:
            ep_name = rng.choice(EP_NAMES_ES if rng.random() < 0.6 else EP_NAMES_EN)
            sep_ep = " - " if rng.random() < 0.5 else " "
            ep_t = f"{sep_ep}{ep_name}"
        else:
            ep_t = ""
        return f"{title_str}{yr} {s}x{e:02d}{ep_t} {q}{lang}{ext}".strip()
    elif style == 2:  # Temporada N [Cap.NEE]
        return f"{title_str}{yr} - Temporada {s} {q}[Cap.{s}{e:02d}]{lang}{ext}".strip()
    elif style == 3:  # Temp.N Cap.E
        return f"{title_str} - Temp.{s} Cap.{e} ({rng.choice(['HDTV Castellano', 'WEB-DL 1080p Dual', 'DVDRip ESP'])}){ext}".strip()
    elif style == 4:  # T{s} E{e} or T{s} C{e}
        tag = rng.choice([f"T{s} E{e:02d}", f"T{s} C{e:02d}"])
        return f"{title_str} {tag} {q}{lang}{ext}".strip()
    elif style == 5:  # Season pack
        pack = rng.choice([f"Temporada {s} Completa", f"- Temporada {s} [Caps.{s}01-{s}10]"])
        return f"{title_str} {pack} {q}{lang}".strip()
    elif style == 6:  # Bare S*100+E
        return f"{title_str} {s}{e:02d} {q}{lang}{ext}".strip()
    elif style == 7:  # Episode-first order ("1x01 Title @Serietvfilms.mkv", "S01E01-Title-EpName.mkv")
        ep_name = rng.choice(EP_NAMES_EN)
        if rng.random() < 0.5:
            return f"{s}x{e:02d} {title_str} @Serietvfilms{ext or '.mkv'}"
        return f"S{s:02d}E{e:02d}-{title_str}-{ep_name}{ext or '.mkv'}"
    elif style == 8:  # Studio/brand-prefixed series ("Marvel's Loki - s1e01 ...", "HBO's ...")
        studio = rng.choice(STUDIO_PREFIXES)
        ep_name = rng.choice(EP_NAMES_EN)
        if studio.endswith("."):
            dots = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(title_str)).strip(".")
            return f"{studio}{dots}.S{s:02d}E{e:02d}.{ep_name.replace(' ', '.')}.WEBRip.x264-GRP.mkv"
        return f"{studio}{title_str} - s{s}e{e:02d} {ep_name}{ext or '.mkv'}"
    elif style == 9:  # Underscore / Italian REPACK / Morpheus / HDitaly WEB-DLMux style
        sub9 = rng.randrange(3)
        if sub9 == 0:
            u = re.sub(r"\s+", "_", title_str)
            return f"{u}-S{s:02d}E{e:02d}{ext or '.mp4'}"
        dots = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(title_str)).strip(".")
        ep_t = rng.choice(EP_NAMES_EN).replace(" ", ".")
        if sub9 == 1:
            return f"{dots}.{s}x{e:02d}({air_yr or 2024})Pilota.ITA.REPACK.AMZN.WEB-DLRip.x264-UBi.mkv"
        grp9 = rng.choice(["AMZN.WEB-DLMux.DD5.1.H.264-Morpheus", "WEBMux.DD5.1.x264-Morpheus", "Bluray.AC3.ITA.DTS.ENG.Subs.x264-HDitaly"])
        return f"{dots}.{s}x{e:02d}.{ep_t}.ITA.ENG.1080p.{grp9}.mkv"
    else:  # Multi-ep or absolute
        if rng.random() < 0.5:
            return f"{title_str} - {s}x{e:02d}-{e+1:02d} {rng.choice(EP_NAMES_ES)} {q}{lang}{ext}".strip()
        return f"{title_str} - Capitulo {e + 20} {q}{lang}{ext}".strip()


def load_blocked_titles():
    blocked = set()
    for fname in ("cases.json", "holdout.json", "eval_extended.json", "eval_1000.json", "eval_torznab_live.json"):
        p = TITLES_DIR / fname
        if p.exists():
            for row in json.loads(p.read_text(encoding="utf-8")):
                blocked.add(norm_key(row["q"]["title"]))
                for a in row["q"].get("aka") or []:
                    blocked.add(norm_key(a))
    return blocked


def maybe_corrupt_q(q: dict, rng: random.Random) -> dict:
    """Simulate real Radarr/Sonarr queries where Spanish AKAs are missing or replaced by foreign AKAs."""
    r = rng.random()
    if r < 0.78:
        return q
    q2 = dict(q)
    if r < 0.90:
        q2["aka"] = []
    else:
        q2["aka"] = rng.sample(NOISY_FOREIGN_AKAS, 3)
    return q2


def add_row(rows: list, entity: str, q: dict, rel: str, same_title: bool, rng: random.Random, pair_prefix_prob: float = 0.28):
    q_use = maybe_corrupt_q(q, rng)
    rows.append({"entity": entity, "q": q_use, "release": rel, "same_title": same_title})
    if rng.random() < pair_prefix_prob and not rel.startswith("["):
        pref = rng.choice(TORZNAB_PREFIXES)
        rows.append({"entity": entity, "q": q_use, "release": f"{pref}{rel}", "same_title": same_title})


def build_examples(catalog, is_series, rng, curated_map, other_titles):
    rows = []
    for title, year, akas in catalog:
        s = rng.randint(1, 5) if is_series else None
        e = rng.randint(1, 14) if is_series else None
        q = {"type": "series" if is_series else "movie", "title": title, "year": year, "aka": akas}
        if is_series:
            q["season"], q["episode"] = s, e
        all_names = [title] + akas
        ent = f"{q['type']}:{title}:{year}"

        # --- Positives (14 per entity) ---
        for _ in range(14):
            chosen = rng.choice(all_names)
            if len(all_names) >= 2 and rng.random() < 0.30:
                a, b = rng.sample(all_names, 2)
                base = f"{mangle_title(a, rng)} ({mangle_title(b, rng)})"
            else:
                base = mangle_title(chosen, rng)
            is_fake = rng.random() < 0.05  # same_title is STILL true for fake ext!
            if is_series:
                es = e if rng.random() < 0.8 else max(1, e + rng.choice([-2, -1, 1, 2]))
                rel = render_series_release(base, s, es, year, rng, fake=is_fake)
            else:
                rel = render_movie_release(base, year, rng, fake=is_fake)
            add_row(rows, ent, q, rel, True, rng)

        # --- Hard Negatives ---
        negs_added = 0
        # 1) Curated hard negatives first
        for wrong_base, wrong_yr in curated_map.get(title, []):
            if is_series and "x" not in wrong_base and rng.random() < 0.55 and wrong_yr is None:
                rel = render_series_release(mangle_title(wrong_base, rng), s, e, None, rng)
            else:
                rel = render_movie_release(mangle_title(wrong_base, rng), wrong_yr, rng)
            add_row(rows, ent, q, rel, False, rng)
            negs_added += 1

        # 1b) Reverse-part + sibling-number + bare Part-1 negatives for ANY numbered sequel (2, 3, 4, II, III, IV)
        m_part = re.match(r"^(.*?)(?:\s*[:\-]\s*|\s+)(?:Part(?:e)?\s*(?:Two|Dos|Three|Tres|Four|Cuatro|2|3|4|II|III|IV)|Vol\.?\s*[234]|(?:II|III|IV|[234]))\b", title, re.I)
        if m_part and m_part.group(1).strip():
            root_t = m_part.group(1).strip()
            for alt_suf in (" - PARTE 1", " Part One", " Parte Uno", " 1", " 2", " 3", " 4", " II", " III"):
                if title.lower().endswith(alt_suf.strip().lower()):
                    continue
                if rng.random() < 0.65:
                    wyr = max(1970, min(2025, year + rng.choice([-6, -3, 3, 6]))) if rng.random() < 0.4 else None
                    rel = render_movie_release(f"{mangle_title(root_t, rng)}{alt_suf}", wyr, rng)
                    add_row(rows, ent, q, rel, False, rng)
                    negs_added += 1
            for bare_ext in (".avi", ".mkv"):
                add_row(rows, ent, q, f"{mangle_title(root_t, rng)}{bare_ext}", False, rng)
                negs_added += 1

        # 2) Programmatic hard negatives until 18 total (including live-discovered failure modes!)
        while negs_added < 18:
            kind = rng.choice([
                "suffix", "suffix", "year_remake", "year_remake", "non_media",
                "prefix_word", "prefix_word", "word_swap", "wrong_type", "random_other",
                "sample_clip", "adult_spam", "group_collision", "crossover_short",
            ])
            base_name = rng.choice(all_names)
            if kind == "suffix":
                suf = rng.choice(EXTRA_SUFFIXES)
                if base_name.lower().endswith(suf.lower()):
                    suf = "Resurrection"
                wrong = f"{mangle_title(base_name, rng)} {suf}"
                wyr = min(2025, year + rng.randint(2, 12)) if rng.random() < 0.6 else None
                rel = render_series_release(wrong, s, e, wyr, rng) if is_series else render_movie_release(wrong, wyr, rng)
            elif kind == "year_remake":
                wrong = mangle_title(base_name, rng)
                if is_series:
                    if year <= 2012 and rng.random() < 0.45:
                        wyr = min(2025, year + rng.choice([12, 15, 20, 25, 27]))
                        rel = f"{wrong} ({wyr}) 1x{e:02d} {rng.choice(QUAL_TAGS)}{rng.choice(LANG_TAGS)}.mkv"
                    else:
                        wyr = max(1955, year - rng.choice([4, 8, 15, 25, 35]))
                        tag_country = "UK " if rng.random() < 0.3 else ""
                        rel = f"{wrong} ({tag_country}{wyr}) {s}x{e:02d} {rng.choice(QUAL_TAGS)}{rng.choice(LANG_TAGS)}.mkv"
                else:
                    shift = rng.choice([-35, -25, -18, -12, -8, -5, 5, 9, 14, 20])
                    wyr = max(1930, min(2025, year + shift))
                    if abs(wyr - year) < 4:
                        wyr = year - 12
                    rel = f"{wrong} ({wyr}) {rng.choice(QUAL_TAGS)}{rng.choice(LANG_TAGS)}.mkv"
            elif kind == "word_swap":
                words = base_name.split()
                if len(words) >= 3:
                    swap = rng.choice(WORD_SWAPS)
                    if swap.lower() != words[0].lower():
                        wrong = f"{swap} {' '.join(words[1:])}"
                        rel = render_series_release(wrong, s, e, year, rng) if is_series else render_movie_release(wrong, year, rng)
                    else:
                        continue
                else:
                    wrong = f"{mangle_title(base_name, rng)} {rng.choice(['de un genio', 'del mal', 'en la oscuridad', 'de la noche'])}"
                    rel = render_series_release(wrong, s, e, None, rng) if is_series else render_movie_release(wrong, None, rng)
            elif kind == "non_media":
                suf = rng.choice(NON_MEDIA_SUFFIXES)
                wrong = f"{mangle_title(base_name, rng)} {suf}"
                is_game = "PS5" in suf or "PC Game" in suf
                rel = render_movie_release(wrong, year + rng.randint(0, 5) if not is_game else None, rng, fake=is_game)
            elif kind == "sample_clip":
                tdot = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(base_name)).strip(".")
                choice = rng.randrange(4)
                if choice == 0:
                    rel = f"{tdot.lower()}.{year}.2160p.uhd.bluray.x265-depth.sample.mkv"
                elif choice == 1:
                    rel = f"{mangle_title(base_name, rng)} ({year}) Official Trailer #1 Sci Fi Thriller.mkv"
                elif choice == 2:
                    rel = f"{mangle_title(base_name, rng)} ({year}) Monologo finale.mp4"
                else:
                    rel = f"{mangle_title(base_name, rng)} - Diary - {year} - Short 25 min - BDRip_576P.AC3.mkv"
            elif kind == "adult_spam":
                w1 = base_name.split()[0]
                mm = rng.randint(1, 12)
                dd = rng.randint(1, 28)
                choice = rng.randrange(3)
                if choice == 0:
                    rel = f"{w1} Rous (aka {w1} Reyes) - LoveStudio - Wild Night - {dd:02d}.{mm:02d}.{year}.mp4"
                elif choice == 1:
                    rel = f"[MYLF] - StudioClub - {year}.{mm:02d}.{dd:02d} - {w1}'s Debut - Performer One, {w1} Feels ({dd:02d}.{mm:02d}.{year}).mp4"
                else:
                    rel = f"[Onlyfans] {w1.lower()}vip, user_{w1.lower()} - Private Clip XXX ({year}-{mm:02d}-{dd:02d}).mp4"
            elif kind == "group_collision":
                ot, oyr = rng.choice(other_titles)
                if norm_key(ot) == norm_key(title):
                    continue
                grp_tag = re.sub(r"[^A-Za-z0-9]+", "", strip_accents(title))[:16]
                odot = re.sub(r"[^A-Za-z0-9]+", ".", strip_accents(ot)).strip(".")
                if is_series:
                    rel = f"{odot}.1x01.Episodio.1.ITA.WEBRIP.x264-{grp_tag}.mkv"
                else:
                    rel = f"{odot}.{oyr}.1080p.WEBRip.x264-{grp_tag}.mkv"
            elif kind == "crossover_short":
                if is_series:
                    rel = f"The Good, the Bart, and the {base_name} {year} 1x01 (1080p H265) - Crossover (V.O.S. Spa-Eng).mkv"
                else:
                    rel = f"Et Dieu crea {base_name} (Fr.{year})_Fr5.{year}-04-28_clo2.mkv"
            elif kind == "prefix_word":
                pre = rng.choice([
                    "Fear", "Fear the", "Fear the", "Tales of", "Tales of the", "Young", "Little", "New", "Super",
                    "El Mundo de", "El Laboratorio de", "La Leyenda de", "Return of", "Beyond",
                ])
                bn_clean = re.sub(r"^the\s+", "", base_name, flags=re.I) if pre.lower().endswith("the") else base_name
                wrong = f"{pre} {mangle_title(bn_clean, rng)}"
                rel = render_series_release(wrong, s, e, None, rng) if is_series else render_movie_release(wrong, None, rng)
            elif kind == "wrong_type":
                if is_series:
                    sub_wt = rng.randrange(3)
                    if sub_wt == 0:
                        rel = f"{mangle_title(base_name, rng)} La Pelicula ({min(2025, year + 4)}) [BluRay 1080p][Castellano].mkv"
                    elif sub_wt == 1:
                        rel = f"{mangle_title(base_name, rng)} - El hombre inmortal ({min(2026, year + 10)}) WEB-DL 1080p Dual.mkv"
                    else:
                        rel = f"{mangle_title(base_name, rng)}.Dietro.Le.Quinte.ITA.NF.DLMux.x264-WRM.mkv"
                else:
                    rel = f"{mangle_title(base_name, rng)} La Serie 1x01 [WEB-DL 1080p][Castellano].mkv"
            else:
                ot, oyr = rng.choice(other_titles)
                if norm_key(ot) == norm_key(title):
                    continue
                rel = render_series_release(mangle_title(ot, rng), s, e, oyr, rng) if is_series else render_movie_release(mangle_title(ot, rng), oyr, rng)
            add_row(rows, ent, q, rel, False, rng)
            negs_added += 1
    return rows


def load_live_torznab_train(blocked: set[str], rng: random.Random) -> list[dict]:
    """Load balanced, diverse real Radarr/Sonarr live Torznab training examples (strictly zero-leakage)."""
    p = TITLES_DIR / "local_data" / "live_torznab_train.json"
    if not p.exists():
        return []
    raw = json.loads(p.read_text(encoding="utf-8"))
    by_ent_pos: dict[str, list[dict]] = {}
    by_ent_neg: dict[str, list[dict]] = {}
    for r in raw:
        q = r["q"]
        if norm_key(q["title"]) in blocked or any(norm_key(a) in blocked for a in (q.get("aka") or [])):
            continue
        if r["same_title"]:
            by_ent_pos.setdefault(r["entity"], []).append(r)
        else:
            by_ent_neg.setdefault(r["entity"], []).append(r)

    out = []
    all_pos_entries = [(ent, rs) for ent, rs in by_ent_pos.items() if rs]
    for ent, pos_list in all_pos_entries:
        # Prioritize diverse prefixes ([kad ...], [torrent ...], [usenet ...], non-English, etc.) up to 16 per entity
        prefixed = [r for r in pos_list if r["release"].startswith("[")]
        unprefixed = [r for r in pos_list if not r["release"].startswith("[")]
        rng.shuffle(prefixed)
        rng.shuffle(unprefixed)
        chosen_pos = prefixed[:9] + unprefixed[:7]
        if len(chosen_pos) < 16:
            rest = [r for r in pos_list if r not in chosen_pos]
            rng.shuffle(rest)
            chosen_pos += rest[: 16 - len(chosen_pos)]
        q_ent = chosen_pos[0]["q"]

        for r in chosen_pos:
            rel = r["release"]
            out.append({"entity": ent, "q": maybe_corrupt_q(q_ent, rng), "release": rel, "same_title": True})
            if rel.startswith("[") and "] " in rel and rng.random() < 0.5:
                out.append({"entity": ent, "q": q_ent, "release": rel.split("] ", 1)[1].strip(), "same_title": True})
            elif not rel.startswith("[") and rng.random() < 0.5:
                out.append({"entity": ent, "q": q_ent, "release": f"{rng.choice(TORZNAB_PREFIXES[:6])}{rel}", "same_title": True})

        # Keep ALL real live hard negatives for this entity (2x + prefixed pair)
        neg_cnt = 0
        for r in by_ent_neg.get(ent, []):
            rel = r["release"]
            for _ in range(2):
                out.append({"entity": ent, "q": q_ent, "release": rel, "same_title": False})
                neg_cnt += 1
            if not rel.startswith("["):
                out.append({"entity": ent, "q": q_ent, "release": f"{rng.choice(TORZNAB_PREFIXES[:6])}{rel}", "same_title": False})
                neg_cnt += 1

        # Add cross-entity hard negatives from OTHER live entities (especially same-franchise siblings like Deadpool vs Deadpool 2!)
        same_type_others = [(o_ent, o_rs) for o_ent, o_rs in all_pos_entries if o_ent != ent and o_rs[0]["q"]["type"] == q_ent["type"]]
        # Prioritize entities sharing a word (e.g. Deadpool / Fullmetal Alchemist / Adventure Time / Star Wars)
        ent_words = set(norm_key(q_ent["title"]).split()) - {"the", "of", "and", "in", "to", "a"}
        siblings = [x for x in same_type_others if ent_words & set(norm_key(x[1][0]["q"]["title"]).split())]
        for _, sib_rs in siblings:
            for r_sib in rng.sample(sib_rs, min(6, len(sib_rs))):
                out.append({"entity": ent, "q": q_ent, "release": r_sib["release"], "same_title": False})
                neg_cnt += 1
        while neg_cnt < max(18, len(chosen_pos)):
            _, o_rs = rng.choice(same_type_others)
            r_o = rng.choice(o_rs)
            out.append({"entity": ent, "q": q_ent, "release": r_o["release"], "same_title": False})
            neg_cnt += 1

    return out


def load_live_10k_train(blocked: set[str], rng: random.Random) -> list[dict]:
    """Load purified, capped 1:1 balanced examples from the 12,670-item external harvest + audited fixes."""
    out = []
    p_main = TITLES_DIR / "local_data" / "live_10k_train_pure.json"
    if p_main.exists():
        by_ent: dict[str, dict[str, list[dict]]] = {}
        for r in json.loads(p_main.read_text(encoding="utf-8")):
            q = r["q"]
            if norm_key(q["title"]) in blocked or any(norm_key(a) in blocked for a in (q.get("aka") or [])):
                continue
            # Avoid Star Wars movie cross-episode negatives teaching a shortcut against Star Wars TV series
            if norm_key(q["title"]) == "star wars" and not r["same_title"] and re.search(r"empire|imperio|tales|clon|s0?1e0?1|1x01", r["release"], re.I):
                continue
            grp = by_ent.setdefault(r["entity"], {"pos": [], "neg": []})
            grp["pos" if r["same_title"] else "neg"].append(r)

        for ent, grp in sorted(by_ent.items()):
            rng.shuffle(grp["pos"])
            rng.shuffle(grp["neg"])
            # Cap at 12 pos + 14 neg per external entity so real live data augments (never drowns) synthetic hard negatives
            for r in grp["pos"][:12] + grp["neg"][:14]:
                q, rel, lbl = r["q"], r["release"], bool(r["same_title"])
                out.append({"entity": ent, "q": maybe_corrupt_q(q, rng), "release": rel, "same_title": lbl})
                if rng.random() < 0.30 and not rel.startswith("["):
                    out.append({"entity": ent, "q": q, "release": f"{rng.choice(TORZNAB_PREFIXES[:6])}{rel}", "same_title": lbl})

    p_aud = TITLES_DIR / "local_data" / "live_10k_audited.json"
    if p_aud.exists():
        for r in json.loads(p_aud.read_text(encoding="utf-8")):
            q = r["q"]
            if norm_key(q["title"]) in blocked or any(norm_key(a) in blocked for a in (q.get("aka") or [])):
                continue
            ent = r["entity"]
            rel = r["release"]
            lbl = bool(r["same_title"])
            for _ in range(2):
                out.append({"entity": ent, "q": maybe_corrupt_q(q, rng), "release": rel, "same_title": lbl})
            if not rel.startswith("["):
                out.append({"entity": ent, "q": q, "release": f"{rng.choice(TORZNAB_PREFIXES[:6])}{rel}", "same_title": lbl})
    return out


def main():
    rng = random.Random(20261211)
    blocked = load_blocked_titles()

    clean_movies = [m for m in MOVIES if norm_key(m[0]) not in blocked and all(norm_key(a) not in blocked for a in m[2])]
    clean_series = [s for s in SERIES if norm_key(s[0]) not in blocked and all(norm_key(a) not in blocked for a in s[2])]
    print(f"Catalog after zero-leakage filter: {len(clean_movies)} movies, {len(clean_series)} series (blocked {len(blocked)} eval keys)")

    curated_map = {}
    for w, neg, wyr in CURATED_HARD_NEGS:
        curated_map.setdefault(w, []).append((neg, wyr))

    all_other = [(m[0], m[1]) for m in clean_movies] + [(s[0], s[1]) for s in clean_series]
    rows = build_examples(clean_movies, False, rng, curated_map, all_other)
    rows += build_examples(clean_series, True, rng, curated_map, all_other)

    live_rows = load_live_torznab_train(blocked, rng)
    print(f"Added live Radarr/Sonarr Torznab training examples: {len(live_rows)} (pos={sum(r['same_title'] for r in live_rows)}, neg={sum(not r['same_title'] for r in live_rows)})")
    rows += live_rows

    live10k_rows = load_live_10k_train(blocked, rng)
    print(f"Added live 10k+ external Mularr training examples: {len(live10k_rows)} (pos={sum(r['same_title'] for r in live10k_rows)}, neg={sum(not r['same_title'] for r in live10k_rows)})")
    rows += live10k_rows

    # Strict entity-grouped 88% train / 12% val split
    entities = sorted({r["entity"] for r in rows})
    rng.shuffle(entities)
    cut = int(0.88 * len(entities))
    train_ent = set(entities[:cut])

    train_rows = [r for r in rows if r["entity"] in train_ent]
    val_rows = [r for r in rows if r["entity"] not in train_ent]
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, data in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        p = OUT_DIR / name
        with p.open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pos_tr = sum(r["same_title"] for r in train_rows)
    pos_va = sum(r["same_title"] for r in val_rows)
    print(f"Wrote train={len(train_rows)} (pos={pos_tr}) and val={len(val_rows)} (pos={pos_va}) to {OUT_DIR}")


if __name__ == "__main__":
    main()
